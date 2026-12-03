"""Inference-only cumulative raw-key memory; values never change."""
import torch
from .prefix_kv import PrefixKVDecoder, attend


class EvictedKeyMean:
    def __init__(self):
        self.total = None
        self.count = 0

    def add(self, keys):
        """keys: [batch, heads, evicted tokens, dimension], before RoPE."""
        if not keys.shape[2]:
            return
        increment = keys.double().sum(dim=2)
        self.total = increment if self.total is None else self.total + increment
        self.count += keys.shape[2]

    def mean(self, dtype):
        if not self.count:
            raise ValueError('No evicted keys yet')
        return (self.total / self.count).to(dtype)


class MeanEvictedKVDecoder(PrefixKVDecoder):
    def __init__(self, model, capacity=1024):
        super().__init__(model, capacity)
        self.means = [EvictedKeyMean() for _ in self.cache]

    @torch.no_grad()
    def step(self, token):
        x = self.model.gpt_neox.embed_in(token.reshape(1, 1))
        for i, layer in enumerate(self.model.gpt_neox.layers):
            a = layer.attention
            z = layer.input_layernorm(x)
            q, k, v = a.query_key_value(z).view(1, 1, a.num_attention_heads, 3*a.head_size).permute(0, 2, 1, 3).chunk(3, -1)
            if self.cache[i] is not None:
                k = torch.cat((self.cache[i][0], k), 2)
                v = torch.cat((self.cache[i][1], v), 2)
            indices = torch.arange(k.shape[2], device=x.device)
            out, _ = attend(a, q, k, v, indices[-1:], indices)
            out = a.dense(out.transpose(1, 2).reshape(1, 1, -1))
            if self.model.config.use_parallel_residual:
                x = layer.mlp(layer.post_attention_layernorm(x)) + out + x
            else:
                x = x + out
                x = layer.mlp(layer.post_attention_layernorm(x)) + x
            recent = self.capacity - self.slots
            excess = max(0, k.shape[2] - recent)
            if excess:
                self.means[i].add(k[:, :, :excess])
                mean = self.means[i].mean(k.dtype)[0]
                a.virtual_keys.copy_(mean[:, None, :].expand_as(a.virtual_keys))
            self.cache[i] = (k[:, :, -recent:], v[:, :, -recent:])
        return self.model.embed_out(self.model.gpt_neox.final_layer_norm(x))[0, 0]
