from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

from .attention import GroupReader, rotary_tables


class AdaptedQwen(nn.Module):
    def __init__(self, base, layout, budget):
        super().__init__()
        cfg = base.config
        if cfg.model_type != "qwen2" or getattr(cfg, "rope_scaling", None):
            raise ValueError("This experiment supports Qwen2 checkpoints with standard RoPE")
        if not 0 < budget < 1:
            raise ValueError("Budget must be between zero and one")
        self.base = base
        self.groups = cfg.num_key_value_heads
        self.heads = cfg.num_attention_heads // self.groups
        self.dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.layout = layout
        self.readers = nn.ModuleList(
            GroupReader(self.groups, self.dim, layout, budget) for _ in base.model.layers
        )

    @classmethod
    def load(cls, location, layout, budget, device, revision=None):
        # K80 runs preserve fp32 computation. The reference weights are loaded once.
        base = AutoModelForCausalLM.from_pretrained(
            location, revision=revision, torch_dtype=torch.float32, attn_implementation="eager"
        )
        return cls(base, layout, budget).to(device)

    def trainable_parameters(self, tune_projections, train_gate, freeze_reader=False):
        self.requires_grad_(False)
        readers, projections = [], []
        for reader, layer in zip(self.readers, self.base.model.layers):
            for name, param in reader.named_parameters():
                is_gate = name.startswith("gate_")
                if (is_gate and train_gate) or (not is_gate and not freeze_reader):
                    readers.append(param.requires_grad_(True))
            if tune_projections and not freeze_reader:
                for module in (layer.self_attn.q_proj, layer.self_attn.o_proj):
                    projections.extend(param.requires_grad_(True) for param in module.parameters())
        return readers, projections

    def group_queries(self, attention, x):
        batch, length, _ = x.shape
        return attention.q_proj(x).reshape(batch, length, self.groups, self.heads, self.dim)

    def _layer(self, hidden, layer, reader, cos, sin, policy, targets):
        x = layer.input_layernorm(hidden)
        attn = layer.self_attn
        batch, length, _ = x.shape
        q = self.group_queries(attn, x)
        k = attn.k_proj(x).reshape(batch, length, self.groups, self.dim)
        v = attn.v_proj(x).reshape_as(k)
        value, aux, trace = reader(q, k, v, cos, sin, policy, targets)
        hidden = hidden + attn.o_proj(value.flatten(2))
        return hidden + layer.mlp(layer.post_attention_layernorm(hidden)), aux, trace

    def forward(self, ids, policy, targets=None, checkpoint_layers=False):
        if policy.trace and checkpoint_layers:
            raise ValueError("Tracing is available outside checkpointed training")
        hidden = self.base.model.embed_tokens(ids)
        if checkpoint_layers and not hidden.requires_grad:
            hidden = hidden.detach().requires_grad_(True)
        cos, sin = rotary_tables(ids.shape[1], self.dim, self.base.config.rope_theta, hidden)
        aux = hidden.new_zeros((), dtype=torch.float32)
        traces = []
        for index, (layer, reader) in enumerate(zip(self.base.model.layers, self.readers)):
            layer_policy = replace(
                policy,
                threshold=None if policy.threshold is None else policy.threshold[index],
                mask=None if policy.mask is None else policy.mask[index],
                read_strength=None if policy.read_strength is None else policy.read_strength[index],
                gate_teacher=None if policy.gate_teacher is None else policy.gate_teacher[index],
            )

            def run(x, strength, layer=layer, reader=reader, layer_policy=layer_policy):
                active_policy = replace(layer_policy, read_strength=strength)
                h, loss, _ = self._layer(x, layer, reader, cos, sin, active_policy, targets)
                return h, loss

            if checkpoint_layers:
                hidden, layer_loss = checkpoint(run, hidden, layer_policy.read_strength, use_reentrant=True)
            else:
                hidden, layer_loss, trace = self._layer(
                    hidden, layer, reader, cos, sin, layer_policy, targets
                )
                if policy.trace:
                    traces.append(trace)
            aux = aux + layer_loss
        return self.base.model.norm(hidden), aux / len(self.readers), traces

    def token_losses(self, hidden, labels, chunk=32, predictions=False, checkpoint_logits=False):
        losses, top = [], []
        for x, target in zip(hidden.split(chunk), labels.split(chunk)):
            def project(states, ids):
                logits = self.base.lm_head(states).float()
                return F.cross_entropy(logits, ids, reduction="none")

            if checkpoint_logits:
                loss = checkpoint(project, x, target, use_reentrant=True)
            elif predictions:
                logits = self.base.lm_head(x).float()
                loss = F.cross_entropy(logits, target, reduction="none")
                top.append(logits.argmax(dim=-1))
            else:
                loss = project(x, target)
            losses.append(loss)
        return torch.cat(losses), torch.cat(top) if predictions else None

    def experiment_state(self):
        return {name: value.detach().cpu() for name, value in self.experiment_parameters().items()}

    def experiment_parameters(self):
        return {
            name: value
            for name, value in self.named_parameters()
            if name.startswith("readers.") or ".self_attn.q_proj." in name
            or ".self_attn.o_proj." in name
        }
