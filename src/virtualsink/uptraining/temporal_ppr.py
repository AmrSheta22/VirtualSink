"""Isolated native-Qwen adapter: landmark routing + frozen KV + sparse attention."""
import math
import types

import torch

from virtualsink.attention.temporal_ppr import RouterConfig, route, block_layout, sparse_attention
from .alternating_windows import rotate
from .frozen_prefix import frozen_scores


def _forward(self, x):
    cfg = self.temporal_ppr_config
    batch, length, _ = x.shape
    q, k, v = [p(x).view(batch, length, -1, self.head_dim).transpose(1, 2)
               for p in (self.q_proj, self.k_proj, self.v_proj)]
    # Group routes with shared KV heads, keeping GQA gathering hardware aligned.
    groups = self.heads // self.kv_heads
    router_q = q.reshape(batch, self.kv_heads, groups, length, self.head_dim).mean(2)
    router_q = router_q[..., ::cfg.block_size, :]
    pad = math.ceil(length/cfg.block_size)*cfg.block_size-length
    padded = torch.nn.functional.pad(k, (0, 0, 0, pad))
    landmarks = padded.reshape(batch, self.kv_heads, -1, cfg.block_size, self.head_dim).sum(-2)
    counts = torch.full((landmarks.shape[-2],), cfg.block_size, device=x.device)
    counts[-1] -= pad
    landmarks = landmarks/counts[:, None]
    remote, gates, diagnostics = route(router_q, landmarks, cfg)
    blocks, biases, local_count = block_layout(remote, gates, length, cfg)
    blocks, biases = [t.repeat_interleave(groups, 1) for t in (blocks, biases)]
    # Original frozen-prefix coordinates remain independent of distant real KV.
    logits, values = frozen_scores(self, q)
    positions = torch.arange(length, device=x.device)
    q, k = rotate(q, positions, self.rope_theta), rotate(k, positions, self.rope_theta)
    k, v = [t.repeat_interleave(groups, 1) for t in (k, v)]
    out, mass = sparse_attention(q, k, v, blocks, biases, local_count, cfg, logits, values)
    self.temporal_ppr_diagnostics = diagnostics
    return self.o_proj(out.transpose(1, 2).reshape(batch, length, -1)), mass


def install_temporal_ppr(model, config):
    """Install after frozen prefix capture; never modifies pretrained tensors.

    Reset packed sequences only. Historical token KV stays resident for the
    sequence; this is sparse computation, not bounded-memory streaming.
    """
    if not isinstance(config, RouterConfig):
        raise TypeError("RouterConfig required")
    for layer in model.model.layers:
        a = layer.self_attn
        if not hasattr(a, "frozen_sink_keys") or a.sink_disabled:
            raise ValueError("install and enable immutable frozen KV first")
        if getattr(a, "diffusion_steps", 1) != 1:
            raise ValueError("value diffusion and block routing cannot be combined implicitly")
    for layer in model.model.layers:
        a = layer.self_attn
        a.temporal_ppr_config = config
        a.forward = types.MethodType(_forward, a)
    return model
