# Temporal Personalized PageRank block routing pilot

This implementation selects historical token blocks outside an exact sliding
token window. It does not diffuse values along the local token-attention matrix.
Each landmark is the mean raw key of a completed block. A block's first query
token determines its route for that block, grouped by shared KV head. No future
query token or incomplete historical block contributes to routing.

The directed graph combines local backward edges and power-of-two backward
shortcuts, plus optionally caller-supplied causal historical edges. Edge families
receive equal structural mass; a configurable mixture adds semantic softmax
weights on that sparse support. This first version does not run an ANN semantic
index to add arbitrary new edges. The direct semantic-top-k control scans all
past landmarks in bounded query batches. Historical edges must have been observed
before the query; index direction validation alone cannot establish provenance.

Row-stochastic P uses a self-loop only for the earliest dangling landmark.
Propagation starts from a one-hot seed and applies K directed restart updates.
K is a finite approximation, not a claim of convergence. A reverse sparse
adjacency provides deterministic fixed-order sums on legacy CUDA. Query batches
bound transient score storage, although training autograd retains intermediates
across those batches; long-context memory scaling remains to be measured.

Candidates whose blocks overlap any query's local window are excluded. Only
positive, reachable PPR candidates can be selected. Normalized gates use
log(PPR)/temperature minus the logsumexp across all eligible remote candidates,
before top-k selection. Invalid slots are -1 padded. Local tokens and four frozen
KV slots have no router bias. One joint softmax includes their nonzero values.
The raw-PPR and ungated variants are explicit ablations. Gates remain enabled at
evaluation in the normalized/raw variants; this differs from published SAS
inference, which removes training gates after context ranking.

Frozen KV is captured sequentially from the first four TRAINING tokens before
optimization and serialized once on MOHESR. Its exact bytes are shared with
Bibalex. All arms use the same sink scoring coordinates: the existing frozen
prefix positions and query saturation at the 128-token local-window coordinate,
including the wider SWA control. Frozen buffers are excluded from optimizers and
their hashes are checked after training.

`reference` gathers selected KV tiles and runs portable PyTorch attention.
`triton` implements block-sparse online softmax and gradients for Q/K/V, selected
block biases and frozen-key logits on SM80+ GPUs. FP32 IEEE dot products and a
fixed-order reverse-membership K/V backward are correctness-first choices.
Backward scans block membership; no production speedup is claimed. Frozen values
are intentionally nontrainable. The Triton physical-mass diagnostic is detached
and must not be used for an auxiliary gradient objective. Full historical token
KV remains resident for each reset sequence: this is not bounded-memory streaming.

## Frozen pilot protocol

Eight methods x three data-order seeds (1729, 2718, 3141) per hardware/backend:

- frozen SWA, 128 real tokens;
- frozen budget-matched SWA, 192 real tokens;
- direct semantic top-2 remote blocks, normalized gates;
- structural PPR, K=8, normalized gates;
- semantic-weighted PPR, K=4, normalized gates;
- semantic-weighted PPR, K=8, normalized gates;
- semantic-weighted PPR, K=8, raw PPR gates;
- semantic-weighted PPR, K=8, no attention gates.

All remote arms use 32-token blocks, 128 local tokens, up to two remote blocks,
four shared frozen slots, alpha=.15, temperature=1, no age decay. Maximum real
attention budget is 192 tokens, plus four sinks; shorter prefixes have fewer
eligible remote tokens. All use the original Qwen2.5-0.5B FP32 checkpoint and
the existing pinned WikiText token files, 24 attention-only optimizer updates,
512-token reset sequences, identical seed-specific training orders and learning
rates. Final weights are evaluated on four validation and eight test sequences.
No best-test checkpoint selection, tolerance relaxation, or outcome-driven seed
selection is permitted. This is a small implementation pilot; it cannot establish
long-context retrieval, streaming quality or general speed/memory superiority.

Source, plan, token, model, canonical prefix and per-trial result hashes are
recorded under `artifacts/temporal-ppr-block-routing-20261104-r2` for A100 and
`artifacts/temporal-ppr-block-routing-20261104-r3` for K80. Each cluster
has its own results and report; GPU classes are never pooled for timing or
quality comparisons. Failed attempts remain visible, and recovery uses a new
immutable revision or a fresh attempt after diagnosis. Run correctness gates
before dependent trials, inspect logs at least 20 seconds after submission,
and require application progress rather than a Slurm job number alone.

Revision r1 passed the 19-test A100 kernel gate. Its Bibalex gate and dependent
trials were cancelled while pending because another experiment occupied the
available GPUs. Revision r2 moves canonical prefix capture to MOHESR, with no
change to routing equations, test tolerances, methods, training data or budgets.

The r2 K80 full-model gate caught PyTorch 1.12's nondeterministic CUDA gather
backward, and its dependent trials were cancelled before training. Revision r3
adds a reference-only deterministic incidence-contraction backward and passes the
full-model gate with strict determinism still enabled. This uses extra backward
workspace O(selected tokens * sequence tokens) per tile. The r2 A100 Triton
experiment remains unchanged. Both releases have byte-identical scientific plans
and canonical prefix file/tensor hashes. Never pool their timing results.

Active trial arrays: Bibalex `227095` (24 cases), MOHESR `13830` (four workers,
six fresh-process cases each). Dependent report jobs: `227096` and `13832`.
MOHESR's current runtime QoS allows one active worker. Eight methods and three
seeds are preserved despite this concurrency constraint. Both full-model gates
passed before dependent trials started. Reports require every planned case and
check source, asset, prefix, adapter and metrics identities; missing or failed
cases produce an incomplete report and a nonzero exit status.

## Native model integration

Install after loading a native Qwen model and capturing the canonical prefix:

```python
from virtualsink.attention.temporal_ppr import RouterConfig
from virtualsink.uptraining.frozen_prefix import install_frozen_prefix
from virtualsink.uptraining.temporal_ppr import install_temporal_ppr

install_frozen_prefix(model, captured_pairs, capacity=132)
install_temporal_ppr(model, RouterConfig(
    block_size=32, window=128, remote_blocks=2,
    steps=8, alpha=.15, semantic_mix=.5,
    gate="normalized", backend="triton",  # use "reference" on CPU/K80
))
```

The existing native language-loss and attention-only optimizer helpers work with
this adapter. Router configuration must be saved alongside the state dict;
canonical frozen buffers remain checkpointed. The adapter accepts reset packed
sequences and does not implement a generation KV-cache API. Always run the
SM80+ numerical/gradient gate before selecting `backend="triton"` on a new
runtime. The implementation currently uses FP32 and requires frozen sink values.
