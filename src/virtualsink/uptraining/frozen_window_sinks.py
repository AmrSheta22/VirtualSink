"""Captured, immutable four-slot KV prefixes for layerwise sliding attention.

Keep fixed RoPE positions0..3 for the virtual prefix. Physical query/key
positions use StreamingLLM-style cache coordinates, with each layer's total
attention capacity INCLUDING the current token and all four virtual slots.
"""
import torch
from .alternating_windows import WindowDecoder, rotate


@torch.no_grad()
def capture_prefix(model, ids):
    if ids.ndim != 1 or len(ids) != 4:
        raise ValueError('exactly four training-prefix tokens required')
    decoder = WindowDecoder(model)
    for token in ids:
        decoder.hidden(token[None])
    return [(k.detach().clone(), v.detach().clone()) for k, v in decoder.cache]


class FrozenSinkDecoder:
    def __init__(self, model, pairs, zero_values=False):
        self.model = model.eval()
        self.windows = [l.self_attn.window_size for l in model.model.layers]
        if len(pairs) != len(self.windows) or any(w is None or w <= 4 for w in self.windows):
            raise ValueError('finite per-layer capacity greater than four required')
        self.prefix = []
        for layer, (k, v) in zip(model.model.layers, pairs):
            expected = (1, layer.self_attn.kv_heads, 4, layer.self_attn.head_dim)
            if k.shape != expected or v.shape != expected:
                raise ValueError('invalid captured prefix shape')
            self.prefix.append((k.detach().clone(), torch.zeros_like(v) if zero_values else v.detach().clone()))
        self.cache = [None] * len(pairs)
        self.position = 0
        self.usage_sum = None
        self.usage_tokens = 0

    @torch.no_grad()
    def hidden(self, ids):
        if ids.ndim != 1 or not len(ids):
            raise ValueError('expected nonempty token vector')
        x = self.model.model.embed_tokens(ids[None]); count = len(ids)
        usages = []
        for i, (layer, window, prefix) in enumerate(zip(self.model.model.layers, self.windows, self.prefix)):
            a = layer.self_attn; recent = window - 4
            z = layer.input_layernorm(x)
            q, k, v = [p(z).view(1, count, -1, a.head_dim).transpose(1, 2)
                       for p in (a.q_proj, a.k_proj, a.v_proj)]
            previous = self.cache[i]; old = 0 if previous is None else previous[0].shape[2]
            if previous is not None:
                k, v = torch.cat((previous[0], k), 2), torch.cat((previous[1], v), 2)
            keep = recent - 1
            self.cache[i] = (k[:, :, -keep:].clone(), v[:, :, -keep:].clone()) if keep else None
            kp = torch.arange(old + count, device=x.device)
            qp = torch.arange(old, old + count, device=x.device)
            groups = a.heads // a.kv_heads
            # Physical-physical distances do not change under a common shift.
            qr = rotate(q, qp + 4, a.rope_theta)
            kr = rotate(k, kp + 4, a.rope_theta).repeat_interleave(groups, 1)
            real = (qr @ kr.transpose(-1, -2)) * a.head_dim ** -.5
            allowed = (kp[None] <= qp[:, None]) & (kp[None] > qp[:, None] - recent)
            real = real.masked_fill(~allowed, -torch.inf)
            # Virtual queries saturate at the layer's final cache coordinate;
            # chunks must not move these four persistent key positions.
            qm = rotate(q, qp.clamp(max=recent-1) + 4, a.rope_theta)
            km = rotate(prefix[0], torch.arange(4, device=x.device), a.rope_theta).repeat_interleave(groups, 1)
            memory = (qm @ km.transpose(-1, -2)) * a.head_dim ** -.5
            weights = torch.cat((memory, real), -1).softmax(-1)
            values = torch.cat((prefix[1].repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)), 2)
            out = weights @ values
            usages.append(weights[0, :, :, :4].sum(1))
            x = x + a.o_proj(out.transpose(1, 2).reshape(1, count, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        usage = torch.stack(usages)
        self.usage_sum = usage if self.usage_sum is None else self.usage_sum + usage
        self.usage_tokens += count; self.position += count
        return self.model.model.norm(x)[0]

    def usage(self):
        return self.usage_sum / self.usage_tokens


class PhysicalPrefixOracle:
    """Independent tokenwise retained-prefix reference, including prefix priming.

Uses a single physical KV bank at each layer; no separate virtual scores.
"""
    def __init__(self, model):
        self.model = model.eval(); self.cache = [None] * len(model.model.layers)

    @torch.no_grad()
    def hidden(self, token):
        x = self.model.model.embed_tokens(token.reshape(1, 1))
        for i, layer in enumerate(self.model.model.layers):
            a = layer.self_attn; w = a.window_size
            z = layer.input_layernorm(x)
            q, k, v = [p(z).view(1, 1, -1, a.head_dim).transpose(1, 2)
                       for p in (a.q_proj, a.k_proj, a.v_proj)]
            if self.cache[i] is not None:
                k, v = [torch.cat((old, new), 2) for old, new in zip(self.cache[i], (k, v))]
            if k.shape[2] > w:
                k, v = [torch.cat((t[:, :, :4], t[:, :, -(w-4):]), 2) for t in (k, v)]
            self.cache[i] = (k.clone(), v.clone())
            # Deliberately separate RoPE construction from the production path.
            def rope(t, positions):
                f = a.rope_theta ** (-torch.arange(0, a.head_dim, 2, device=x.device).float()/a.head_dim)
                phase = torch.outer(positions.float(), f).repeat(1, 2)[None, None]
                left, right = t.chunk(2, -1)
                return t * phase.cos() + torch.cat((-right, left), -1) * phase.sin()
            keys = rope(k, torch.arange(k.shape[2], device=x.device))
            query = rope(q, torch.tensor([k.shape[2]-1], device=x.device))
            groups = a.heads // a.kv_heads
            weights = ((query @ keys.repeat_interleave(groups, 1).transpose(-1, -2)) / a.head_dim ** .5).softmax(-1)
            out = weights @ v.repeat_interleave(groups, 1)
            x = x + a.o_proj(out.transpose(1, 2).reshape(1, 1, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.model.model.norm(x)[0]
