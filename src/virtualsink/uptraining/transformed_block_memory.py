"""Role-specific identity-initialized read transforms for detached block memories."""
import torch
from torch import nn
from .block_memory import BlockBank, BlockMemoryLM, BlockLayerState
from .recurrent_sink import _rotate

class TransformedBank(BlockBank):
    def __init__(self,heads,width):
        super().__init__(heads,width)
        identity=torch.eye(width).expand(heads,3,width,width).clone()
        self.key_matrix=nn.Parameter(identity.clone())
        self.value_matrix=nn.Parameter(identity.clone())

    def project_queries(self,q):
        # Equivalent to transforming each memory key; shared across all its blocks.
        return torch.einsum('bhte,hrde->bhtrd',q,self.key_matrix)

    def project_values(self,probability,values):
        b,h,s,d=values.shape
        sums=(probability.reshape(b,h,-1,3,1)*values.reshape(b,h,-1,3,d)).sum(2)
        return torch.einsum('bhrd,hrde->bhe',sums,self.value_matrix)

class TransformedBlockMemoryLM(BlockMemoryLM):
    def __init__(self,base,capacity=128,block_size=None):
        super().__init__(base,capacity,block_size)
        self.memory=nn.ModuleList([TransformedBank(l.self_attn.heads,l.self_attn.head_dim) for l in base.model.layers])
        self.memory.to(base.model.embed_tokens.weight.device)

    def get_extra_state(self):
        return dict(version=1,capacity=self.capacity,block_size=self.block_size,
                    architecture='block_role_read_matrix_v1')

    def _layer(self, layer, bank, x, saved, position, read_memory, read_null,
               zero_memory_values, role_mask):
        a = layer.self_attn
        batch, length, _ = x.shape
        z = layer.input_layernorm(x)
        raw_q, new_k, new_v = [p(z).view(batch, length, -1, a.head_dim).transpose(1, 2)
                              for p in (a.q_proj, a.k_proj, a.v_proj)]
        old = saved.key.shape[2]
        keys, values = torch.cat((saved.key, new_k), 2), torch.cat((saved.value, new_v), 2)
        q = _rotate(raw_q, torch.arange(position, position + length, device=x.device), a.rope_theta)
        k = _rotate(keys, torch.arange(position - old, position + length, device=x.device), a.rope_theta)
        groups = a.heads // a.kv_heads
        importance = saved.importance
        projected_q = bank.project_queries(raw_q)
        outputs, stats = [], []
        for t in range(length):
            right = old + t + 1
            left = max(0, right - self.capacity)
            if right > self.capacity:
                # One lifetime score leaves with its physical token, before the current read.
                evicted = position + t - self.capacity
                saved = bank.accumulate(saved, keys[:, :, left - 1].repeat_interleave(groups, 1),
                    values[:, :, left - 1].repeat_interleave(groups, 1), importance[:, :, 0],
                    evicted % self.block_size + 1, self.block_size)
                importance = importance[:, :, 1:]
            pk = k[:, :, left:right].repeat_interleave(groups, 1)
            pv = values[:, :, left:right].repeat_interleave(groups, 1)
            physical = (q[:, :, t, None] * pk).sum(-1) * a.head_dim ** -.5
            null = (q[:, :, t] * bank.null_weight).sum(-1, keepdim=True) + bank.null_bias[None, :, None]
            if not read_null:
                null = torch.full_like(null, -torch.inf)
            mk, mv = saved.memory_key, saved.memory_value
            memory = (projected_q[:, :, t, None] * mk.reshape(batch, a.heads, -1, 3, a.head_dim)).sum(-1).flatten(2) * a.head_dim ** -.5
            memory = memory + bank.role_bias.repeat(1, mk.shape[2] // 3)[None]
            if not read_memory:
                memory = torch.full_like(memory, -torch.inf)
            elif role_mask is not None:
                mask = torch.tensor(role_mask, device=x.device, dtype=torch.bool).repeat(mk.shape[2] // 3)
                memory = memory.masked_fill(~mask, -torch.inf)
            probability = torch.cat((physical, null, memory), -1).softmax(-1)
            count = right - left
            received = probability[:, :, :count]
            importance = torch.cat((importance, torch.zeros_like(received[:, :, :1])), -1) + received
            out = (received[..., None] * pv).sum(2)
            if not zero_memory_values:
                out = out + bank.project_values(probability[:, :, count + 1:], mv)
            outputs.append(out)
            stats.append(torch.cat((probability[:, :, count:count + 1],
                probability[:, :, count + 1:].reshape(batch, a.heads, -1, 3).sum(2)), -1))
        attended = torch.stack(outputs, 2).transpose(1, 2).reshape(batch, length, -1)
        x = x + a.o_proj(attended)
        x = x + layer.mlp(layer.post_attention_layernorm(x))
        result = BlockLayerState(keys[:, :, -self.capacity:].clone(), values[:, :, -self.capacity:].clone(),
                                importance.clone(), *saved.tensors()[3:])
        return (x, *result.tensors(), torch.stack(stats, 2))

