"""Differentiable SWA with immutable captured KV and fixed prefix coordinates.

Four prefix slots count against total attention capacity, including self.
Capture once from training tokens BEFORE optimization; never recapture while
the projections train. Buffers are checkpointed but are not optimizer inputs.
"""
import hashlib

import torch

from .alternating_windows import rotate


def install_frozen_prefix(model, pairs, capacity, zero_values=False, position_capacity=None):
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 4:
        raise ValueError("frozen-prefix total capacity must exceed four")
    if position_capacity is None:position_capacity=capacity
    if isinstance(position_capacity,bool) or not isinstance(position_capacity,int) or position_capacity<=4:
        raise ValueError("frozen-prefix coordinate capacity must exceed four")
    if len(pairs) != len(model.model.layers):
        raise ValueError("one captured KV pair per layer is required")
    # Validate all layers before changing any model state.
    for layer, (key, value) in zip(model.model.layers, pairs):
        a = layer.self_attn
        if hasattr(a, "frozen_sink_keys"):
            raise ValueError("frozen prefix already installed")
        expected = (1, a.kv_heads, 4, a.head_dim)
        if key.shape != expected or value.shape != expected:
            raise ValueError("captured tensors must have shape (1, KV_heads, 4, head_dim)")
        if not torch.isfinite(key).all() or not torch.isfinite(value).all():
            raise ValueError("captured prefix must be finite")
    for layer, (key, value) in zip(model.model.layers, pairs):
        a = layer.self_attn
        a.register_buffer("frozen_sink_keys", key.detach().clone())
        a.register_buffer("frozen_sink_values", torch.zeros_like(value) if zero_values else value.detach().clone())
        a.window_size = capacity - 4
        a.frozen_total_capacity = capacity
        a.frozen_position_window = position_capacity - 4
        a.sink_disabled = False
        for name, param in a.named_parameters():
            if name.startswith("sink_"):
                param.requires_grad_(False)


def frozen_scores(attention, raw_query):
    """Real-real scores keep relative RoPE; prefix queries saturate at capacity-1."""
    a = attention
    positions = torch.arange(raw_query.shape[-2], device=raw_query.device)
    coordinate_window=getattr(a,'frozen_position_window',a.window_size)
    qm = rotate(raw_query, positions.clamp(max=coordinate_window-1)+4, a.rope_theta)
    km = rotate(a.frozen_sink_keys, torch.arange(4, device=raw_query.device), a.rope_theta)
    groups = a.heads // a.kv_heads
    km = km.repeat_interleave(groups, 1)
    values = a.frozen_sink_values[0].repeat_interleave(groups, 0)
    with torch.autocast(raw_query.device.type, enabled=False):
        dtype = torch.float64 if raw_query.dtype == torch.float64 else torch.float32
        logits = (qm.to(dtype) @ km.to(dtype).transpose(-1,-2)) * a.head_dim ** -.5
    return logits, values


def prefix_digest(model):
    digest = hashlib.sha256()
    for layer in model.model.layers:
        for name in ("frozen_sink_keys", "frozen_sink_values"):
            tensor = getattr(layer.self_attn, name)
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
