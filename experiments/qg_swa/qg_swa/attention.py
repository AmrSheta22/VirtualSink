from bisect import bisect_left
from dataclasses import dataclass
from math import log
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .data import LOCAL_CONTEXT


@dataclass(frozen=True)
class Layout:
    window: int = 512
    block: int = 64
    top_k: int = 2
    local_chunk: int = 128
    post_rope: bool = False
    fusion: str = "fixed"
    retrieval_positions: str = "original"
    descriptor: str = "envelope"
    routing_query: str = "mean"

    def __post_init__(self):
        if min(self.window, self.block, self.top_k, self.local_chunk) < 1:
            raise ValueError("Window, block size, top-k and chunk size must be positive")
        if self.fusion not in {"fixed", "joint"}:
            raise ValueError("Fusion must be fixed or joint")
        if self.retrieval_positions not in {"original", "rebase"}:
            raise ValueError("Retrieved positions must be original or rebase")
        if self.descriptor not in {"envelope", "representatives"}:
            raise ValueError("Descriptor must be envelope or representatives")
        if self.routing_query not in {"mean", "head_max"}:
            raise ValueError("Routing query must be mean or head_max")

    @property
    def first_retrieval(self):
        return self.window + self.block - 1


@dataclass
class Policy:
    mode: str = "gated"
    budget: float = 0.2
    temperature: float = 1.0
    hard_fraction: float = 0.0
    threshold: Optional[Tensor] = None
    mask: Optional[Tensor] = None
    offload: bool = False
    trace: bool = False
    exploration: float = 0.0
    teacher_block: bool = False
    read_strength: Optional[Tensor] = None
    gate_teacher: Optional[Tensor] = None


@dataclass
class Trace:
    logits: Tensor
    opened: Tensor
    block_reads: Tensor
    block_scores: Tensor
    hits: Tensor
    host_bytes: int


def apply_rope(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


def rotary_tables(length, head_dim, theta, reference):
    dims = torch.arange(0, head_dim, 2, device=reference.device, dtype=torch.float32)
    inv_freq = 1.0 / theta ** (dims / head_dim)
    positions = torch.arange(length, device=reference.device, dtype=torch.float32)
    phase = positions[:, None] * inv_freq[None, :]
    phase = torch.cat((phase, phase), dim=-1)
    return phase.cos().to(reference.dtype), phase.sin().to(reference.dtype)


def local_attention(q, k, v, window, chunk, return_partition=False):
    batch, length, groups, heads, dim = q.shape
    k, v = k.transpose(1, 2), v.transpose(1, 2)
    outputs = []
    partitions = []
    for start in range(0, length, chunk):
        stop = min(length, start + chunk)
        left = max(0, start - window + 1)
        distance = (
            torch.arange(start, stop, device=q.device)[:, None]
            - torch.arange(left, stop, device=q.device)
        )
        keys = k[:, :, left:stop]
        query = q[:, start:stop].transpose(1, 2).reshape(batch, groups, -1, dim)
        scores = (query * dim ** -0.5) @ keys.transpose(-1, -2)
        scores = scores.reshape(batch, groups, stop - start, heads, stop - left)
        scores = scores.masked_fill(
            ((distance < 0) | (distance >= window))[None, None, :, None], -torch.inf
        )
        if return_partition:
            partitions.append(scores.float().logsumexp(dim=-1).transpose(1, 2))
        weights = scores.softmax(dim=-1, dtype=torch.float32).to(v.dtype).flatten(2, 3)
        result = weights @ v[:, :, left:stop]
        outputs.append(result.reshape(batch, groups, stop - start, heads, dim).transpose(1, 2))
    output = torch.cat(outputs, dim=1)
    return (output, torch.cat(partitions, dim=1)) if return_partition else output


class BlockStore:
    def __init__(self, keys, values, routing_keys, blocks, block_size, offload, descriptor="envelope"):
        end = blocks * block_size
        self.block_size = block_size
        bank = routing_keys[:, :end].unflatten(1, (blocks, block_size))
        self.descriptor = descriptor
        if descriptor == "envelope":
            self.lower = bank.amin(dim=2)
            self.upper = bank.amax(dim=2)
        else:
            units = F.normalize(bank.float(), dim=-1)
            representatives = []
            for section in units.tensor_split(min(4, block_size), dim=2):
                distance = (section - section.mean(dim=2, keepdim=True)).square().sum(dim=-1)
                index = distance.argmax(dim=2, keepdim=True).unsqueeze(-1)
                index = index.expand(-1, -1, -1, -1, section.shape[-1])
                representatives.append(section.gather(2, index).squeeze(2))
            self.representatives = torch.stack(representatives, dim=3)
        self.keys = keys[:, :end].cpu() if offload else keys[:, :end]
        self.values = values[:, :end].cpu() if offload else values[:, :end]
        self.offload = offload
        self.host_bytes = 0

    def score(self, batch, group, query, eligible):
        directions = query.unsqueeze(-1) if query.ndim == 2 else query.transpose(1, 2)
        if self.descriptor == "representatives":
            anchors = self.representatives[batch, :eligible, group]
            affinity = anchors.flatten(1, 2).bmm(directions).amax(dim=-1)
            return affinity.reshape(len(query), eligible, -1).amax(dim=-1) * query.shape[-1] ** 0.5
        upper = self.upper[batch, :eligible, group].float()
        lower = self.lower[batch, :eligible, group].float()
        positive = directions.clamp_min(0)
        negative = directions.clamp_max(0)
        return (upper.bmm(positive) + lower.bmm(negative)).amax(dim=-1)

    def fetch(self, batch, group, selected):
        offsets = torch.arange(self.block_size, device=selected.device)
        positions = (selected.unsqueeze(-1) * self.block_size + offsets).flatten(1)
        device = self.keys.device
        batch, group = batch.to(device), group.to(device)
        indices = positions.to(device)
        keys = self.keys[batch[:, None], indices, group[:, None]]
        values = self.values[batch[:, None], indices, group[:, None]]
        if self.offload:
            self.host_bytes += (keys.numel() + values.numel()) * keys.element_size()
        return positions, keys.to(positions.device), values.to(positions.device)


class GroupReader(nn.Module):
    def __init__(self, groups, head_dim, layout, budget):
        super().__init__()
        self.layout = layout
        self.gate_weight = nn.Parameter(torch.zeros(groups, head_dim))
        self.gate_bias = nn.Parameter(torch.full((groups,), log(budget / (1 - budget))))
        self.route_scale = nn.Parameter(torch.zeros(groups, head_dim))
        self.mix_logit = nn.Parameter(torch.full((groups,), 0.0 if layout.fusion == "joint" else -2.0))

    def gate_logits(self, pooled_queries):
        score = (pooled_queries * self.gate_weight.float()).sum(dim=-1)
        return score * pooled_queries.shape[-1] ** 0.5 + self.gate_bias.float()

    def forward(self, q, k, v, cos, sin, policy, targets=None):
        batch, length, groups, heads, dim = q.shape
        layout = self.layout
        query = apply_rope(q, cos[None, :, None, None], sin[None, :, None, None])
        key = apply_rope(k, cos[None, :, None], sin[None, :, None])
        local_only = (
            policy.mode in {"pure", "closed"}
            or (policy.mode == "calibrate" and policy.threshold is None)
            or length <= layout.first_retrieval
        )
        use_partition = layout.fusion == "joint" and not local_only
        local = local_attention(query, key, v, layout.window, layout.local_chunk, use_partition)
        if use_partition:
            local, local_partition = local
        zero = q.new_zeros((), dtype=torch.float32)
        if policy.mode in {"pure", "closed"} or length <= layout.first_retrieval:
            return local, zero, None

        pooled = F.normalize(q.float().mean(dim=3), dim=-1)
        gate_logits = self.gate_logits(pooled)
        positions = torch.arange(length, device=q.device)
        eligible = (positions >= layout.first_retrieval)[None, :, None]
        recall = targets is not None and policy.mode in {"train", "train_always"}
        if recall:
            positive = (targets >= 0) & eligible[0, :, 0]

        auxiliary = zero
        if policy.mode == "train":
            probability = (gate_logits / policy.temperature).sigmoid()
            eligible_slice = slice(layout.first_retrieval, None)
            usage = probability[:, eligible_slice].mean(dim=(0, 1))
            auxiliary = 8 * (usage - policy.budget).square().mean()
            if policy.gate_teacher is not None:
                logits = gate_logits[:, eligible_slice]
                teacher_labels = policy.gate_teacher[:, eligible_slice].to(logits.dtype)
                auxiliary = auxiliary + 0.5 * F.binary_cross_entropy_with_logits(logits, teacher_labels)
            if recall:
                labels = positive.unsqueeze(-1)
                negatives = ((targets == LOCAL_CONTEXT) & eligible[0, :, 0]).unsqueeze(-1)
                supervision = F.softplus(-gate_logits) * labels + F.softplus(gate_logits) * negatives
                auxiliary = auxiliary + 0.1 * supervision.sum() / (
                    (labels.sum() + negatives.sum()) * groups
                ).clamp_min(1)
            threshold = 0.0 if policy.threshold is None else policy.threshold
            hard = gate_logits > threshold
            if policy.exploration and policy.hard_fraction:
                hard = hard | (torch.rand_like(probability) < policy.exploration)
            if policy.hard_fraction == 1:
                opened = hard
            elif policy.hard_fraction == 0:
                opened = torch.ones_like(hard)
            else:
                opened = hard | (torch.rand_like(probability) >= policy.hard_fraction)
            strength = probability + policy.hard_fraction * (
                hard.to(probability.dtype) - probability
            ).detach()
            if recall:
                opened = opened | positive.unsqueeze(-1)
        elif policy.mode in {"always", "train_always"}:
            opened = torch.ones_like(gate_logits, dtype=torch.bool)
            strength = torch.ones_like(gate_logits) if policy.read_strength is None else policy.read_strength
        elif policy.mode in {"oracle", "query_topk"}:
            if targets is None:
                raise ValueError("Diagnostic routing needs labeled query positions")
            limit = (positions - layout.window + 1) // layout.block
            query_rows = (targets >= 0) & (targets < limit)
            opened = query_rows.unsqueeze(-1).expand_as(gate_logits)
            strength = torch.ones_like(gate_logits)
        elif policy.mode == "random":
            if policy.mask is None or policy.mask.shape != gate_logits.shape:
                raise ValueError("Random policy needs a matched mask for this layer and input")
            opened = policy.mask.to(q.device)
            strength = torch.ones_like(gate_logits)
        elif policy.mode in {"gated", "calibrate"}:
            if policy.threshold is None and policy.mode == "gated":
                raise ValueError("Gated evaluation needs a threshold")
            threshold = torch.inf if policy.threshold is None else policy.threshold
            opened = gate_logits > threshold
            strength = torch.ones_like(gate_logits)
        else:
            raise ValueError(f"Unknown policy {policy.mode}")

        opened = opened & eligible
        reads = torch.zeros_like(opened, dtype=torch.long) if policy.trace else None
        scores = torch.zeros_like(reads) if policy.trace else None
        hits = torch.zeros_like(opened) if policy.trace else None
        rows = opened.transpose(0, 1).nonzero()
        if not rows.numel():
            trace = Trace(gate_logits, opened, reads, scores, hits, 0) if policy.trace else None
            return local, auxiliary, trace

        routing_key = key if layout.post_rope else k
        routing_heads = query if layout.post_rope else q
        if layout.routing_query == "head_max":
            routing_query = routing_heads
        else:
            routing_query = F.normalize(query.float().mean(dim=3), dim=-1) if layout.post_rope else pooled
        n_blocks = (length - layout.window) // layout.block
        store = BlockStore(
            k, v, routing_key, n_blocks, layout.block, policy.offload and q.is_cuda,
            layout.descriptor,
        )
        row_positions = rows[:, 0].tolist()
        deltas, indices = [], []
        router_loss = zero
        start = 0
        for count in range(1, n_blocks + 1):
            boundary = layout.first_retrieval + count * layout.block
            stop = bisect_left(row_positions, boundary, lo=start)
            if start == stop:
                continue
            position, example, group = rows[start:stop].unbind(dim=-1)
            start = stop
            direction = routing_query[example, position, group].float()
            scale = 1 + self.route_scale[group].float().tanh()
            if layout.routing_query == "head_max":
                scale = scale.unsqueeze(1)
            direction = F.normalize(direction * scale, dim=-1)
            logits = store.score(example, group, direction, count)
            k_read = min(count, layout.top_k)
            selection_logits = logits
            if policy.mode == "oracle" or (policy.teacher_block and recall):
                target = targets[example, position]
                candidates = torch.arange(count, device=q.device)
                selection_logits = logits.masked_fill(candidates == target[:, None], torch.inf)
            selected = selection_logits.topk(k_read, dim=-1).indices
            if layout.retrieval_positions == "rebase":
                selected = selected.sort(dim=-1).values
            selected_scores = logits.gather(1, selected)
            remote_positions, keys, values = store.fetch(example, group, selected)
            if layout.retrieval_positions == "rebase":
                start_slot = position - layout.window + 1 - k_read * layout.block
                remote_positions = start_slot[:, None] + torch.arange(k_read * layout.block, device=q.device)
            keys = apply_rope(keys, cos[remote_positions], sin[remote_positions])
            read_query = query[example, position, group]
            attention = (read_query * dim ** -0.5).bmm(keys.transpose(1, 2)).float()
            if use_partition:
                selected_scores = selected_scores - selected_scores.mean(dim=1, keepdim=True)
            bias = selected_scores.repeat_interleave(layout.block, dim=1)
            attention = attention + bias[:, None]
            remote = attention.softmax(dim=-1).to(values.dtype).bmm(values)
            mix = self.mix_logit[group].float().unsqueeze(-1)
            if use_partition:
                mix = mix + attention.logsumexp(dim=-1) - local_partition[example, position, group]
            blend = strength[example, position, group, None] * mix.sigmoid()
            deltas.append((remote - local[example, position, group]) * blend.unsqueeze(-1).to(q.dtype))
            indices.append((example * length + position) * groups + group)

            if targets is not None:
                target = targets[example, position]
                valid = (target >= 0) & (target < count)
                if recall:
                    label = target.masked_fill(~valid, -100)
                    router_loss = router_loss + F.cross_entropy(logits, label, reduction="sum")
                if policy.trace:
                    hits[example, position, group] = ((selected == target[:, None]).any(1) & valid)
            if policy.trace:
                reads[example, position, group] = k_read
                scores[example, position, group] = count

        if recall:
            auxiliary = auxiliary + 0.1 * router_loss / (positive.sum() * groups).clamp_min(1)
        updated = local.reshape(-1, heads, dim).index_add(0, torch.cat(indices), torch.cat(deltas))
        trace = Trace(gate_logits, opened, reads, scores, hits, store.host_bytes) if policy.trace else None
        return updated.reshape_as(local), auxiliary, trace
