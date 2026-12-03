"""Layerwise causal window schedules and chunked, bounded-cache evaluation.

No summaries, sinks, extra attention operations or new learned parameters.
Cache raw keys and rotate at cache-relative positions. For ordinary RoPE this
preserves relative distances without extrapolating absolute positions to 400K.
"""
import torch


ARMS = ('alternating', 'wide', 'local', 'full')


def windows(arm, layers, small=512, large=2048):
    if arm not in ARMS or layers < 1 or not 0 < small <= large:
        raise ValueError('invalid attention schedule')
    return [None if arm == 'full' else
            (small if arm == 'local' or (arm == 'alternating' and i % 2 == 0) else large)
            for i in range(layers)]


def configure(model, arm, small=512, large=2048):
    schedule = windows(arm, len(model.model.layers), small, large)
    for layer, window in zip(model.model.layers, schedule):
        layer.self_attn.window_size = window
        layer.self_attn.sink_disabled = True
        for name, parameter in layer.self_attn.named_parameters():
            if name.startswith('sink_'):
                parameter.requires_grad_(False)
    return schedule


def rotate(x, positions, theta):
    dim = x.shape[-1]
    inv = 1 / theta ** (torch.arange(0, dim, 2, device=x.device).float() / dim)
    phase = positions.float()[:, None] * inv[None]
    phase = torch.cat((phase, phase), -1)[None, None]
    half = dim // 2
    return x * phase.cos() + torch.cat((-x[..., half:], x[..., :half]), -1) * phase.sin()


class WindowDecoder:
    """Evaluate consecutive chunks; retained state is at most window-1 per layer.

Each query sees at most window physical entries, including itself. Chunking
adds temporary K/V and score storage, explicitly distinct from retained cache.
"""
    def __init__(self, model):
        self.model = model.eval()
        self.windows = [layer.self_attn.window_size for layer in model.model.layers]
        if any(w is None for w in self.windows):
            raise ValueError('continuous decoder requires finite windows')
        if any(not layer.self_attn.sink_disabled for layer in model.model.layers):
            raise ValueError('this decoder requires disabled virtual sinks')
        self.cache = [None] * len(self.windows)
        self.position = 0

    @torch.no_grad()
    def hidden(self, ids):
        if ids.ndim != 1 or len(ids) == 0:
            raise ValueError('expected a nonempty token vector')
        x = self.model.model.embed_tokens(ids[None])
        count = len(ids)
        for index, (layer, window) in enumerate(zip(self.model.model.layers, self.windows)):
            a = layer.self_attn
            z = layer.input_layernorm(x)
            q, k, v = [p(z).view(1, count, -1, a.head_dim).transpose(1, 2)
                       for p in (a.q_proj, a.k_proj, a.v_proj)]
            previous = self.cache[index]
            old = 0 if previous is None else previous[0].shape[2]
            if previous is not None:
                k, v = torch.cat((previous[0], k), 2), torch.cat((previous[1], v), 2)
            keep = window - 1
            self.cache[index] = (k[:, :, -keep:].clone(), v[:, :, -keep:].clone()) if keep else None
            kp = torch.arange(old + count, device=x.device)
            qp = torch.arange(old, old + count, device=x.device)
            q = rotate(q, qp, a.rope_theta)
            keys = rotate(k, kp, a.rope_theta)
            groups = a.heads // a.kv_heads
            keys, values = keys.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
            scores = (q @ keys.transpose(-1, -2)) * a.head_dim ** -.5
            allowed = (kp[None] <= qp[:, None]) & (kp[None] > qp[:, None] - window)
            out = scores.masked_fill(~allowed, -torch.inf).softmax(-1) @ values
            x = x + a.o_proj(out.transpose(1, 2).reshape(1, count, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        self.position += count
        return self.model.model.norm(x)[0]
