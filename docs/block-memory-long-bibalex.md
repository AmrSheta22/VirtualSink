# Longer Qwen block-memory uptraining and complete-article evaluation

Authorized26 October2026 after consulting the referenced LSTM chat. User selected
longer Qwen uptraining plus full-article evaluation. This is not a continuation
of the128-update frozen-backbone initialization pilot.

## Matched training protocol

Fresh pretrained Qwen2.5-0.5B base, pinned revision
`060db6499f32faf8b98477b0a26969ef7d8b9987`, for three arms: explicit block memory,
null-only, and FIFO. The block arm uses memory bias -4; there is no new -8
memory-initialization arm. Null initialization remains bias -8, score weights
zero. Backbone and random pooling-query initialization match across arms.

Follow the ordinary-memory LSTM long-training protocol:

- 2,048 optimizer iterations, seed1729, same ordered whole WikiText articles.
- First128 iterations freeze the backbone. Block/null update only their active
  virtual parameters; FIFO performs matched forward passes without updates.
- Next1,920 iterations train all active pretrained parameters, with the same
  trainable memory/null parameters for their respective arms.
- Physical window128 includes the current token; eviction block128. Memory
  persists through whole articles, resets at authoritative document boundaries.
- Two contiguous256-token segments per connected update. Two separately carried
  ordinary causal CE trajectories, weight1 each, see identical token cursors.
  This matches the LSTM ordinary arm's two passes, not its auxiliary teacher arm.
- Detach both physical cache and every memory tensor after each optimizer update.
  Direct gradient credit spans at most512 tokens; forward context is longer.
- AdamW, gradient clipping1. Memory LR3e-4, pretrained LR1e-5;64-step warmups
  and the same cosine decay to10% as the LSTM driver. Preserve memory optimizer
  moments when backbone training starts.
- Atomic full checkpoints every64 iterations and at pause/completion, including
  model, optimizer, both stream states, cursor/token counts, RNG and identity.
- Select best checkpoint using post-eviction CE on the first eligible long
  validation article, its first2,048 predictions, every256 iterations.

The initialization pilot's memory LR0.01 is not reused: this experiment matches
the LSTM long-training schedule. LSTM-specific cell timescales and initial
mass1e-4 calibration are not applied to explicit block summaries. Bias -4 remains
the approved architecture initialization; no recalibration suppresses it.
The memory bank grows, so total-state budgets differ even with matched physical
windows. No claim of equal memory cost is made.

Expected budget is computed from pinned article lengths before submission.
The reference protocol yields1,016,397 distinct input predictions over241 whole
articles plus768 predictions of the next. Two ordinary passes score each input
twice per update. Each arm must match the exact expected cursor/token count.
No corpus wraparound or inferred EOS boundaries.

## Correctness and GPU gate

43 local tests passed. These include exact next-update checkpoint/resume for
all three arms with frozen or trainable backbone, control parameter ownership,
frozen-backbone digest equality through warmup, full-backbone gradient/update
after transfer, preserved Adam moments, two-trajectory/data-cursor agreement,
block arithmetic/causality/streaming checks, and non-overlapping evaluation bands.
All43 tests rerun in the Slurm gate.

The GPU gate performs two real512-token, two-pass updates on pretrained Qwen:
one memory-only update and one full-backbone update. It checks every new memory
gradient, pretrained attention/embedding gradients, unchanged backbone before
transfer and a changed backbone afterward. It writes and reloads an actual
full model/Adam/two-stream checkpoint in the existing GPU allocation and checks
exact tensor round-trip and finite Adam moments. Long training cannot start
unless this gate produces a passed report and exits successfully.

## Full final evaluation

After training, load each arm's validation-selected best checkpoint. Score all
57 test and57 validation articles in full, longest first, through16,350 input
positions where available. There is no4K final cap. Keep memory across every
article and reset only between documents.

Six trajectories: block enabled, same block weights with memory reads disabled
(null retained), same weights with memory values zeroed (logits retained), same
weights with all virtual reads disabled, trained null-only, and trained FIFO.
The block interventions have the same selected checkpoint. Each full-article
policy starts from fresh state; downstream physical caches can change with it.

Save per-token losses and per-layer/head role attention. Report token-weighted
CE overall, after eviction/publication, and0–4K/4–8K/8–12K/12–16K, with token and
article counts. Paired per-article differences are needed to check whether a
few long articles dominate the aggregate. Final test results do not select
checkpoints. These articles have already been inspected in earlier experiments;
this remains a one-seed exploratory experiment.

## Isolation and execution

New isolated release: `artifacts/block-memory-long-qwen05-20261026-r1` locally,
`/cluster/users/alex116u1/data/block-memory-long-qwen05-20261026-r1` remotely.
Frozen source/runtime hashes, pinned corpus manifest and pretrained hashes are
verified. Previous experiments and unrelated local work are preserved.

Each arm has two sequential training allocations, each a seven-day Slurm limit
with a160-hour internal budget and SIGUSR1 checkpoint handling. A continuation
loads the saved checkpoint, or exits if already complete. Two slices are a
bounded fallback; evaluation explicitly fails if2,048 iterations are unfinished.
Evaluation jobs have48-hour limits and no training pause signal.

The gate/block/FIFO use comp002; null uses comp003, both used successfully by
prior Qwen evaluations. Exclude comp013/016. All scripts source the frozen
`hpc/hpc_runtime.sh`. Collect with `python hpc/collect_block_long.py`; add
`--scores` for full per-token evaluation outputs. Inspect every submission's
logs after at least20 seconds; a job ID alone does not confirm execution.

Training is expected to take several days. Use actual full-backbone gate/update
timings for a revised estimate; do not extrapolate the frozen128-step pilot as
though it had the same optimization cost.

Submitted job identities:

- Full-size gate218239; all43 cluster numerical checks passed in6.84 seconds.
- Block training218240, continuation218241.
- Null training218246, continuation218247.
- FIFO training218249, continuation218250.
- Full-article evaluations: block218242, no-memory218243, zero-values218244,
  all-virtual-disabled218245, null218248, FIFO218251.

Training jobs depend on gate success; evaluation depends on the respective
continuation completing. Source and expected-budget artifacts are saved beside
`jobs.tsv`. Gate stdout/stderr were inspected after more than20 seconds, with
RUNNING/HEARTBEAT/model-loading output and empty stderr. At that observation the
real-model optimizer/checkpoint gate was still running and long training was
waiting on its dependency.

## Verified full-size gate result

Gate218239 completed successfully, exit0, on Tesla K80 / PyTorch1.12.1+cu113.
The memory-only two-pass update took153.50 seconds. The full-backbone update
took178.21 seconds; both passes matched exactly within each update, and memory,
attention-projection and embedding gradients were connected and finite.
Frozen-backbone equality and subsequent backbone change were verified.
Actual full model/Adam/two-stream checkpoint reload reproduced all model/state
tensors exactly, with finite optimizer moments. Peak reserved memory was
9,703,522,304 bytes (about9.04 GiB). All43 numerical tests also passed on cluster.

Training dependencies cleared after the gate. These short profiles suggest
roughly four days of training per arm before checkpoint/validation overhead
and full-article evaluation, but actual production throughput and scheduling
determine completion. The bounded continuation allocations remain available.

All three primary jobs are verified RUNNING beyond mere Slurm allocation:
block218240 and FIFO218249 on comp002, null218246 on comp003. Each completed
initial validation and emitted its training startup event from the Python
driver. Their stdout/stderr were inspected well beyond20 seconds after
submission; all three stderr files were empty. Long-run quality results are
pending. Checkpoint continuations and final evaluations remain dependency queued.
