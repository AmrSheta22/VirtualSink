"""Parameter-free diffusion over a fixed, causal, chunk-banded attention graph.

No dense T-by-T tensor, projection, or new Parameter is constructed. Probability
blocks are shared by every hop, with gradients retained through their reuse.
This packed-sequence backend intentionally has no streaming KV-cache interface.
"""
import math

import torch


MODES = ("anchored_ppr", "uniform", "original_ppr")


def validate_mix(mix):
    if isinstance(mix, bool) or not math.isfinite(mix) or not 0 <= mix <= 1:
        raise ValueError("diffusion mix must be finite and between 0 and 1")


def scheduled_mix(completed_updates, ramp_updates=128):
    """Zero at initialization, one after ramp_updates completed optimizer steps."""
    if (isinstance(completed_updates, bool) or not isinstance(completed_updates, int)
            or completed_updates < 0 or isinstance(ramp_updates, bool)
            or not isinstance(ramp_updates, int) or ramp_updates < 1):
        raise ValueError("completed updates must be nonnegative and ramp updates positive integers")
    return min(1.0, completed_updates / ramp_updates)


def validate_diffusion(steps, alpha, mode):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("diffusion steps must be a positive integer")
    if isinstance(alpha, bool) or not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("diffusion alpha must be finite and between 0 and 1")
    if mode not in MODES:
        raise ValueError(f"diffusion mode must be one of {MODES}")


def diffuse_attention(q, k, v, w, b, sink_values, window_size,
                      chunk_size, steps, alpha, mode, sink_logits=None, mix=1.0):
    """Inputs are validated by sink_attention; sink axes are (H,S,D).

    anchored_ppr: Z1=P V; Z(k+1)=(1-alpha) P Zk+alpha Z1;
                  output=G ZK + B Vsink.
    uniform:      output=G mean(P V,...,P**K V) + B Vsink.
    original_ppr: H0=V; H(k+1)=(1-alpha)(Aphysical Hk+B Vsink)+alpha V.

    W includes self. The physical support is at most K*(W-1)+1 tokens.
    Chunk width is capped by W, bounding stored probability entries by 2*T*W
    per batch/head. Invalid entries inside a block are exactly zero.
    """
    validate_diffusion(steps, alpha, mode)
    validate_mix(mix)
    if mode == "original_ppr" and mix != 1:
        raise ValueError("mixing is supported for anchored_ppr and uniform only")
    if window_size is None:
        raise ValueError("value diffusion requires a finite sliding window")
    length = q.shape[-2]
    chunk_size = min(chunk_size, window_size)
    with torch.autocast(q.device.type, enabled=False):
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        query, key, initial = q.to(dtype), k.to(dtype), v.to(dtype)
        blocks, gates, sources = [], [], []
        for start in range(0, length, chunk_size):
            end = min(start + chunk_size, length)
            left, right = max(0, start - window_size + 1), end
            qc = query[:, :, start:end]
            scores = (qc @ key[:, :, left:right].transpose(-1, -2)) * q.shape[-1] ** -0.5
            qi = torch.arange(start, end, device=q.device)[:, None]
            ki = torch.arange(left, right, device=q.device)[None, :]
            allowed = (ki <= qi) & (ki >= qi - window_size + 1)
            scores = scores.masked_fill(~allowed, -torch.inf)
            sink = (qc @ w.to(dtype).transpose(-1, -2) + b.to(dtype)[None, :, None, :]
                    if sink_logits is None else sink_logits[:, :, start:end].to(dtype))
            joint = torch.softmax(torch.cat((scores, sink), -1), -1)
            width = right - left
            physical = joint[..., :width]
            gates.append(physical.sum(-1))
            sources.append(joint[..., width:] @ sink_values.to(dtype))
            # Compute conditional physical transport directly from scores:
            # dividing by a nearly zero physical gate is numerically unsafe.
            transport = torch.softmax(scores, -1) if mode != "original_ppr" else physical
            blocks.append((start, end, left, right, transport))

        gate = torch.cat(gates, -1)
        source = torch.cat(sources, -2)

        def propagate(states):
            return torch.cat([weights @ states[:, :, left:right]
                              for _, _, left, right, weights in blocks], -2)

        if mode == "original_ppr":
            states = initial
            for _ in range(steps):
                states = (1 - alpha) * (propagate(states) + source) + alpha * initial
            output = states
        else:
            anchor = propagate(initial)
            states = anchor
            if mode == "uniform":
                total = states
                for _ in range(1, steps):
                    states = propagate(states)
                    total = total + states
                states = total / steps
            else:
                for _ in range(1, steps):
                    states = (1 - alpha) * propagate(states) + alpha * anchor
            if mix != 1:
                states = (1 - mix) * anchor + mix * states
            output = gate.unsqueeze(-1) * states + source
    return output.to(v.dtype), gate
