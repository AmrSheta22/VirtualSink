"""Causal block-landmark PageRank and differentiable sparse attention routing.

Only the first query in a block determines its route. Completed key blocks are
landmarks, so a route never depends on a later token in its query block.
The graph is sparse; diffusion is processed in bounded query batches. The
semantic component weights existing shortcuts, avoiding an all-pairs indexer.
"""
from dataclasses import dataclass
import math

import torch

_TOPOLOGY_CACHE = {}


class _LegacyDeterministicGather(torch.autograd.Function):
    """Legacy CUDA gather backward via a fixed-order incidence contraction.

    PyTorch 1.12's gather backward uses forbidden floating scatter_add even
    when selected valid KV positions are unique. This reference-only fallback
    spends O(selected_tokens * sequence_tokens) backward workspace per tile;
    the SM80 Triton path has its own sparse deterministic backward.
    """
    @staticmethod
    def forward(ctx, value, index):
        ctx.save_for_backward(index)
        ctx.length = value.shape[-2]
        return torch.gather(value, 2, index[..., None].expand(-1, -1, -1, value.shape[-1]))

    @staticmethod
    def backward(ctx, gradient):
        index, = ctx.saved_tensors
        positions = torch.arange(ctx.length, device=index.device)
        incidence = (index[..., :, None] == positions).to(gradient.dtype)
        return incidence.transpose(-1, -2) @ gradient, None


def gather_selected(value, index):
    if value.is_cuda and int(torch.__version__.split('.')[0]) < 2:
        return _LegacyDeterministicGather.apply(value, index)
    return torch.gather(value, 2, index[..., None].expand(-1, -1, -1, value.shape[-1]))


@dataclass(frozen=True)
class RouterConfig:
    block_size: int = 32
    window: int = 128
    remote_blocks: int = 2
    steps: int = 8
    alpha: float = .15
    semantic_mix: float = .5
    temperature: float = 1.
    query_batch: int = 4
    method: str = "ppr"
    gate: str = "normalized"
    age_decay: float = 0.
    backend: str = "reference"

    def __post_init__(self):
        for name in ("block_size", "window", "steps", "query_batch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(name + " must be a positive integer")
        if isinstance(self.remote_blocks, bool) or not isinstance(self.remote_blocks, int) or self.remote_blocks < 0:
            raise ValueError("remote_blocks must be a nonnegative integer")
        for name in ("alpha", "semantic_mix", "temperature", "age_decay"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(name + " must be finite")
        if not 0 < self.alpha <= 1 or not 0 <= self.semantic_mix <= 1:
            raise ValueError("invalid restart or semantic mixture")
        if self.temperature <= 0 or self.age_decay < 0:
            raise ValueError("invalid temperature or age decay")
        if self.method not in ("ppr", "semantic", "swa") or self.gate not in ("normalized", "raw", "none"):
            raise ValueError("unsupported routing/gate method")
        if self.backend not in ("reference", "triton"):
            raise ValueError("unsupported attention backend")


def topology(blocks, local_blocks, device, historical_edges=None):
    """Union local, dyadic, optional historical causal edges, with family masses.

    Historical edges are caller-supplied, already-observed edges (M,E_h), -1
    padded. Their provenance must predate the query; this function also checks
    that every destination precedes its source. Never symmetrize this graph.
    """
    cache_key = (blocks, local_blocks, str(device))
    if historical_edges is None and cache_key in _TOPOLOGY_CACHE:
        return _TOPOLOGY_CACHE[cache_key]
    if historical_edges is not None:
        historical_edges = torch.as_tensor(historical_edges, dtype=torch.long).cpu()
        if historical_edges.ndim != 2 or historical_edges.shape[0] != blocks:
            raise ValueError("historical edges must have shape (blocks, degree)")
        if ((historical_edges < -1) | (historical_edges >= torch.arange(blocks)[:, None])).any():
            raise ValueError("historical edges must point strictly backward or be -1")
    rows, masses = [], []
    for i in range(blocks):
        if i == 0:
            rows.append([0]); masses.append([1.]); continue
        families = [list(range(max(0, i-local_blocks), i)),
                    [i-(1 << p) for p in range(i.bit_length()) if (1 << p) <= i]]
        if historical_edges is not None:
            families.append(sorted(set(x for x in historical_edges[i].tolist() if x >= 0)))
        families = [f for f in families if f]
        edges = sorted(set(x for f in families for x in f))
        rows.append(edges)
        masses.append([sum(1/len(f)/len(families) for f in families if j in f) for j in edges])
    degree = max(map(len, rows))
    indices = torch.zeros(blocks, degree, dtype=torch.long, device=device)
    prior = torch.zeros(blocks, degree, device=device)
    for i, (row, mass) in enumerate(zip(rows, masses)):
        indices[i, :len(row)] = torch.tensor(row, device=device)
        prior[i, :len(row)] = torch.tensor(mass, device=device)
    # Reverse sparse adjacency supports fixed-order sums on legacy CUDA,
    # where floating scatter_add is nondeterministic / rejected in strict mode.
    incoming = [[] for _ in range(blocks)]
    for source, row in enumerate(rows):
        for slot, destination in enumerate(row):
            incoming[destination].append(source*degree+slot)
    width = max(map(len, incoming))
    reverse = torch.zeros(blocks, width, dtype=torch.long, device=device)
    mask = torch.zeros(blocks, width, dtype=torch.bool, device=device)
    for j, entries in enumerate(incoming):
        reverse[j, :len(entries)] = torch.tensor(entries, dtype=torch.long, device=device)
        mask[j, :len(entries)] = True
    indices._ppr_incoming = (reverse, mask)
    if historical_edges is None:
        _TOPOLOGY_CACHE[cache_key] = (indices, prior)
    return indices, prior


def transition(query, landmarks, config, historical_edges=None):
    """Return sparse row-stochastic P: indices (M,E), weights (B,G,M,E).

    Query and key landmarks have shape (B,G,M,D). Query landmarks must be
    causal first-token queries; key landmarks summarize completed blocks.
    """
    if query.shape != landmarks.shape or query.ndim != 4:
        raise ValueError("matching (batch, groups, blocks, dim) landmarks required")
    m = query.shape[-2]
    ids, prior = topology(m, math.ceil(config.window/config.block_size), query.device, historical_edges)
    dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    q, k = query.to(dtype), landmarks.to(dtype)
    logits = (q[..., :, None, :] * k[..., ids, :]).sum(-1) / math.sqrt(q.shape[-1])
    age = torch.arange(m, device=q.device)[:, None] - ids
    logits = logits - config.age_decay * age
    semantic = logits.masked_fill(prior == 0, -torch.inf).softmax(-1)
    weights = (1-config.semantic_mix) * prior.to(dtype) + config.semantic_mix * semantic
    return ids, weights


def diffuse(indices, weights, seeds, steps, alpha):
    """Exact K-step P^T diffusion for a query batch; no truncated frontier.

    weights: (B,G,M,E), seeds: (Q,). Transient storage is O(B*G*Q*M*E),
    independent of the total number of queries when Q is bounded.
    """
    b, g, m, e = weights.shape
    if indices.shape != (m, e) or not 0 < alpha <= 1 or steps < 1:
        raise ValueError("invalid transition or diffusion settings")
    seed = torch.nn.functional.one_hot(seeds, m).to(weights.dtype)[None, None]
    pi = seed.expand(b, g, -1, -1)
    incoming = getattr(indices, '_ppr_incoming', None)
    if incoming is not None:
        reverse, mask = incoming
        edge_weights = weights.flatten(-2)[..., reverse].masked_fill(~mask, 0)
        sources = torch.div(reverse, e, rounding_mode='floor')
    else:
        destination = indices.reshape(1, 1, 1, -1).expand(b, g, len(seeds), -1)
    for _ in range(steps):
        if incoming is not None:
            walked = (pi[..., sources]*edge_weights[:, :, None]).sum(-1)
        else:
            walked = torch.zeros_like(pi).scatter_add(-1, destination,
                (pi[..., :, :, None] * weights[:, :, None]).flatten(-2))
        pi = (1-alpha)*walked + alpha*seed
    return pi


def route(query, landmarks, config, historical_edges=None):
    """Return remote indices/log gates (B,G,M,R), plus detached diagnostics.

    Unreachable or in-window candidates remain invalid, including when there
    are fewer than R remote candidates. No epsilon creates artificial edges.
    """
    b, g, m, d = query.shape
    r = min(config.remote_blocks, m)
    if config.method == "swa" or r == 0:
        return (torch.empty(b, g, m, 0, dtype=torch.long, device=query.device),
                query.new_empty(b, g, m, 0), {"remote_mass": 0., "eligible_rows": 0})
    ids = weights = None
    if config.method == "ppr":
        ids, weights = transition(query, landmarks, config, historical_edges)
    indices, gates = [], []
    remote_mass = query.new_zeros(())
    eligible_rows = torch.zeros((), dtype=torch.long, device=query.device)
    gap = math.ceil((config.window-1)/config.block_size)
    for start in range(0, m, config.query_batch):
        seeds = torch.arange(start, min(start+config.query_batch, m), device=query.device)
        eligible = torch.arange(m, device=query.device)[None] < seeds[:, None]-gap
        if config.method == "ppr":
            pi = diffuse(ids, weights, seeds, config.steps, config.alpha)
            eligible = eligible[None, None] & (pi > 0)
            # clamp only protects the log derivative at zero; eligibility stays exact.
            scores = pi.clamp_min(torch.finfo(pi.dtype).tiny).log()/config.temperature
            remote_mass = remote_mass + pi.detach().masked_fill(~eligible, 0).sum()
        else:
            dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
            scores = (query[..., start:start+len(seeds), :].to(dtype)
                      @ landmarks.to(dtype).transpose(-1, -2))/math.sqrt(d)/config.temperature
            eligible = eligible[None, None].expand(b, g, -1, -1)
        scores = scores.masked_fill(~eligible, -torch.inf)
        exists = eligible.any(-1, keepdim=True)
        # Empty rows are normalized safely and then explicitly discarded.
        normalizer = scores.masked_fill(~exists, 0).logsumexp(-1, keepdim=True)
        values, chosen = scores.topk(r, -1)
        valid = torch.isfinite(values)
        chosen = chosen.masked_fill(~valid, -1)
        if config.gate == "normalized":
            values = values-normalizer
        elif config.gate == "none":
            values = torch.zeros_like(values)
        values = values.masked_fill(~valid, 0)
        indices.append(chosen); gates.append(values)
        eligible_rows = eligible_rows + exists.detach().sum()
    return torch.cat(indices, -2), torch.cat(gates, -2), dict(
        remote_mass=remote_mass, eligible_rows=eligible_rows)


def block_layout(remote, log_gates, length, config):
    """Merge exact token-window tiles with disjoint remote tiles, -1 padded."""
    m = math.ceil(length/config.block_size)
    local_count = math.ceil((config.window-1)/config.block_size)+1
    row = torch.arange(m, device=remote.device)[:, None]
    local = row - torch.arange(local_count-1, -1, -1, device=remote.device)[None]
    local = local.masked_fill(local < 0, -1)
    local = local[None, None].expand(*remote.shape[:2], -1, -1)
    return (torch.cat((local, remote), -1),
            torch.cat((log_gates.new_zeros(local.shape), log_gates), -1), local_count)


def reference_attention(q, k, v, blocks, biases, local_count, config, sink_logits, sink_values):
    """Gather only selected KV tiles; one softmax includes frozen nonzero KV.

    q/k/v are repeated to query heads (B,H,N,D). This portable implementation
    works on K80 and provides the oracle for the optional Triton backend.
    """
    b, h, n, d = q.shape
    bs = config.block_size
    outputs, masses = [], []
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    token_offsets = torch.arange(bs, device=q.device)
    for i in range(blocks.shape[-2]):
        start, end = i*bs, min((i+1)*bs, n)
        index = blocks[..., i, :, None]*bs + token_offsets
        valid = (blocks[..., i, :, None] >= 0) & (index < n)
        flat = index.flatten(-2).clamp(0, n-1)
        key, value = [gather_selected(t, flat).to(dtype) for t in (k, v)]
        qc = q[..., start:end, :].to(dtype)
        logits = (qc @ key.transpose(-1, -2))/math.sqrt(d)
        qp = torch.arange(start, end, device=q.device)[:, None]
        kp = index.flatten(-2)[..., None, :]
        remote_slot = (torch.arange(blocks.shape[-1], device=q.device) >= local_count).repeat_interleave(bs)
        allowed = valid.flatten(-2)[..., None, :] & (kp <= qp)
        allowed = allowed & ((kp > qp-config.window) | remote_slot)
        bias = biases[..., i, :].repeat_interleave(bs, -1)[..., None, :]
        logits = (logits+bias).masked_fill(~allowed, -torch.inf)
        weights = torch.cat((logits, sink_logits[..., start:end, :].to(dtype)), -1).softmax(-1)
        physical = weights[..., :flat.shape[-1]]
        out = physical @ value + weights[..., flat.shape[-1]:] @ sink_values.to(dtype)
        outputs.append(out.to(v.dtype)); masses.append(physical.sum(-1))
    return torch.cat(outputs, -2), torch.cat(masses, -1)


def sparse_attention(q, k, v, blocks, biases, local_count, config, sink_logits, sink_values):
    if config.backend == "triton":
        from .temporal_ppr_triton import flash_attention
        return flash_attention(q, k, v, blocks, biases, local_count, config, sink_logits, sink_values)
    return reference_attention(q, k, v, blocks, biases, local_count, config, sink_logits, sink_values)
