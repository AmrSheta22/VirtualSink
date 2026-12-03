"""Training-only Qwen2.5 adapter for Transformers 4.51.3.

Attention diagnostics are physical gates (B,H,T), NOT attention matrices.
No KV cache or padding is supported by this packed-sequence reference backend.
"""

import types

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def sink_attention(q, k, v, w, b, chunk_size=128, recompute=True, window_size=None, sink_values=None,
                   diffusion_steps=1, diffusion_alpha=0.1, diffusion_mode="anchored_ppr", sink_logits=None,
                   diffusion_mix=1.0):
    """Exact zero-value sink softmax, with query-chunk activation recomputation.

    GQA keys/values must already be repeated. FP32 normalization under AMP.
    Chunking reduces live score storage, not quadratic arithmetic.
    """
    from .value_diffusion import validate_diffusion, validate_mix, diffuse_attention
    validate_diffusion(diffusion_steps, diffusion_alpha, diffusion_mode)
    validate_mix(diffusion_mix)
    if diffusion_mode == "original_ppr" and diffusion_mix != 1:
        raise ValueError("mixing is supported for anchored_ppr and uniform only")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if window_size is not None and (isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1):
        raise ValueError("window_size must be a positive integer or None")
    length = q.shape[-2]
    if k.shape != v.shape or q.shape != k.shape or length == 0:
        raise ValueError("expected matching nonempty (B,H,T,D) Q/K/V")

    if sink_logits is not None:
        if (sink_values is None or sink_values.ndim != 3 or sink_logits.ndim != 4
                or sink_logits.shape[:3] != q.shape[:3]
                or sink_logits.shape[-1] != sink_values.shape[1]
                or sink_values.shape[0] != q.shape[1] or sink_values.shape[-1] != q.shape[-1]):
            raise ValueError("invalid frozen sink logits/value shapes")
        # These placeholders are not parameters; frozen-key scores override them.
        w = v.new_zeros(sink_values.shape)
        b = v.new_zeros(sink_values.shape[:2])
    if w.ndim == 2:
        w, b = w[:, None, :], b[:, None]
    if sink_values is None:
        sink_values = v.new_zeros(w.shape)
    if w.shape != sink_values.shape or b.shape != w.shape[:2] or w.shape[0] != q.shape[1] or w.shape[-1] != q.shape[-1]:
        raise ValueError("invalid sink score/value shapes")

    if diffusion_mix > 0 and (diffusion_steps > 1 or diffusion_mode == "original_ppr"):
        return diffuse_attention(q, k, v, w, b, sink_values, window_size,
                                 chunk_size, diffusion_steps, diffusion_alpha, diffusion_mode, sink_logits, diffusion_mix)

    def attend(qc, key, value, weight, bias, virtual_values, positions, key_positions, frozen_logits):
        with torch.autocast(q.device.type, enabled=False):
            dtype = torch.float64 if qc.dtype == torch.float64 else torch.float32
            qc, key = qc.to(dtype), key.to(dtype)
            scores = (qc @ key.transpose(-1, -2)) * q.shape[-1] ** -0.5
            mask = key_positions[None, :] > positions[:, None]
            if window_size is not None:
                mask = mask | (key_positions[None, :] < positions[:, None] - window_size + 1)
            scores = scores.masked_fill(mask, -torch.inf)
            sink = (qc @ weight.to(dtype).transpose(-1, -2) + bias.to(dtype)[None, :, None, :]
                    if frozen_logits is None else frozen_logits.to(dtype))
            lse = torch.logsumexp(scores, -1)
            gate = torch.sigmoid(lse - torch.logsumexp(sink, -1))
            weights = torch.softmax(torch.cat((scores, sink), -1), -1)
            physical_count = scores.shape[-1]
            output = weights[..., :physical_count] @ value.to(dtype)
            output = output + weights[..., physical_count:] @ virtual_values.to(dtype)
        return output.to(value.dtype), gate

    outputs, gates = [], []
    for start in range(0, length, chunk_size):
        end = min(start + chunk_size, length)
        left = max(0, start - window_size + 1) if window_size is not None else 0
        right = end if window_size is not None else length
        args = (q[:, :, start:end], k[:, :, left:right], v[:, :, left:right], w, b, sink_values,
                torch.arange(start, end, device=q.device), torch.arange(left, right, device=q.device),
                None if sink_logits is None else sink_logits[:, :, start:end])
        out, gate = (checkpoint(attend, *args, use_reentrant=(recompute == "reentrant"))
                     if recompute and torch.is_grad_enabled() else attend(*args))
        outputs.append(out)
        gates.append(gate)
    return torch.cat(outputs, -2), torch.cat(gates, -1)


def _forward(self, hidden_states, position_embeddings, attention_mask=None,
             past_key_value=None, **kwargs):
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

    if past_key_value is not None or kwargs.get("use_cache", False):
        raise ValueError("Phase 3 reference adapter requires use_cache=False")
    # HF's causal mask is redundant here. Reject padding/custom masks instead
    # of silently changing their meaning; the runner sends packed full blocks.
    if attention_mask is not None:
        n = hidden_states.shape[1]
        if attention_mask.ndim != 4 or attention_mask.shape[-2] != n or attention_mask.shape[-1] < n:
            raise ValueError("only full, unpadded causal sequences are supported")
        attention_mask = attention_mask[..., :n]
        allowed = torch.ones(n, n, dtype=torch.bool, device=hidden_states.device).tril()
        if not ((attention_mask[..., allowed] == 0).all()
                and (attention_mask[..., ~allowed] < -1e4).all()):
            raise ValueError("padding or custom masks are not supported")
    shape = (*hidden_states.shape[:-1], -1, self.head_dim)
    q, k, v = [proj(hidden_states).view(shape).transpose(1, 2)
               for proj in (self.q_proj, self.k_proj, self.v_proj)]
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    k, v = [repeat_kv(x, self.num_key_value_groups) for x in (k, v)]
    w, b = self.sink_w, self.sink_b
    if getattr(self, "sink_disabled", False):
        w, b = torch.zeros_like(w), torch.full_like(b, -1e6)
    out, gates = sink_attention(q, k, v, w, b,
                                self.sink_chunk_size, self.training)
    out = out.transpose(1, 2).reshape(*hidden_states.shape[:-1], -1)
    return self.o_proj(out), gates


def adapt_qwen(model, chunk_size=128, sink_bias=-3.5):
    """Keep every pretrained tensor intact; insert sink parameters after RoPE."""
    import transformers

    if transformers.__version__ != "4.51.3":
        raise RuntimeError("Phase 3 requires transformers==4.51.3; adapter API is pinned")
    if model.config.model_type != "qwen2" or model.config.use_sliding_window:
        raise ValueError("only full-attention Qwen2/Qwen2.5 is supported")
    if model.config.attention_dropout != 0:
        raise ValueError("reference backend requires attention_dropout=0")
    if chunk_size <= 0 or not torch.isfinite(torch.tensor(sink_bias)):
        raise ValueError("invalid chunk size or sink bias")
    if any(hasattr(layer.self_attn, "sink_w") for layer in model.model.layers):
        raise ValueError("model is already adapted")
    for layer in model.model.layers:
        attn = layer.self_attn
        device = attn.q_proj.weight.device
        # Keep optimizer-owned sink weights in FP32 even with BF16 autocast.
        attn.sink_w = nn.Parameter(torch.empty(model.config.num_attention_heads,
                                              attn.head_dim, device=device))
        attn.sink_b = nn.Parameter(torch.full((model.config.num_attention_heads,),
                                             float(sink_bias), device=device))
        nn.init.normal_(attn.sink_w, std=1e-4)
        attn.sink_chunk_size = chunk_size
        attn.forward = types.MethodType(_forward, attn)
    model.config.use_cache = False
    model.config._attn_implementation = "eager"
    return model


def disable_sinks(model, disabled=True):
    """Standard-attention control through the same numerical backend."""
    for layer in model.model.layers:
        layer.self_attn.sink_disabled = disabled


def parameter_groups(model, mode="attention", base_lr=2e-5, sink_lr=1e-4):
    if mode not in ("attention", "full"):
        raise ValueError("mode must be attention or full")
    base, sinks = [], []
    frozen_prefixes = {name for name, module in model.named_modules() if hasattr(module, "frozen_sink_keys")}
    for name, param in model.named_parameters():
        sink = name.endswith((".sink_w", ".sink_b", ".sink_v"))
        frozen_sink = sink and name.rsplit(".", 1)[0] in frozen_prefixes
        projection = any(f".self_attn.{p}." in name for p in ("q_proj", "k_proj", "v_proj", "o_proj"))
        param.requires_grad_(not frozen_sink and (sink or mode == "full" or projection))
        if param.requires_grad:
            (sinks if sink else base).append(param)
    if not sinks and not frozen_prefixes:
        raise ValueError("adapt model before configuring training")
    return [{"params": base, "lr": base_lr, "weight_decay": 0.01},
            {"params": sinks, "lr": sink_lr, "weight_decay": 0.0}]


def auxiliary_loss(gates, kind="anti_collapse", epsilon=1e-6):
    """Average layer penalties; each head mean is over batch and query tokens.

    Anti-collapse discourages low mean physical mass; it does not equalize heads.
    The supplied objective is retained only as an explicitly selected ablation.
    """
    means = torch.stack([g.float().mean(dim=(0, 2)) for g in gates])
    if kind == "anti_collapse":
        loss = -torch.log(means + epsilon).mean()
    elif kind == "supplied":
        loss = (means * -torch.log(means + epsilon)).sum(-1).mean() * means.shape[-1]
    elif kind == "none":
        loss = means.sum() * 0
    else:
        raise ValueError("unknown auxiliary loss")
    return loss, means
