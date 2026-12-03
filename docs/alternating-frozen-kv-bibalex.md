# Four frozen KV sinks on alternating windows — 28 October 2026

User requested another test preserving four frozen virtual sinks, analogous to
the captured-prefix experiment in chat Verify Qwen uptraining findings
(thread01a122e5-dee2-7e72-8aec-f67528799e15). That chat's successful frozen
control used real training-prefix K/V; its randomized-coordinate follow-up
failed. This test uses captured real KV, not that random follow-up.

## Scientific comparison

Inference only on all three EXISTING final SmolLM2-135M alternating512/2048
checkpoints, seeds1729/2718/3141, from the larger experiment in
/cluster/users/alex116u1/data/alternating-windows-20261027-r2. All three
alternating runs have already completed256 updates. No additional training,
no modification of original checkpoints, no random or learned sink fitting.

Per checkpoint, capture raw unrotated GQA K/V by running the first four
FineWeb TRAINING tokens sequentially through the exact model. The same four
training token IDs are selected before evaluation. Each layer owns four
nonzero captured key/value pairs, kept detached and unchanged thereafter.
Do not capture from test prefixes or tune initialization on validation/test.
Capture is checkpoint-specific because projections and hidden states differ.

Compare three policies on each checkpoint:

1. none: original finite sliding windows, no persistent virtual entries.
2. frozen: four captured KV entries at fixed RoPE positions0..3 and recent
   physical entries, using a standard shared attention softmax.
3. zero_value: identical frozen keys and positions but four zero values,
   separating value content from attention-mass absorption.

Four virtual entries count against each layer's total512/2048 attention
budget, INCLUDING the current physical input. Thus512 layers admit4virtual
+508physical;2048 layers admit4virtual+2044physical. Retain at most total-1
entries between chunks; physical query/key coordinates are cache-relative,
starting at4, and virtual queries saturate at total-1. Physical-to-physical
RoPE distances are unchanged. This deliberately keeps this chat's inclusive
current-token convention: the referenced Pythia test instead saved1024 and
transiently attended1025. Do not describe those conventions as identical.

Evaluate every policy/seed on the same continuous400000 next-token targets
and48 independent8192-token reset segments (393216 targets), reusing the
exact pinned test token array and book concatenation. Reset physical caches
at each segment while reinstalling the same frozen KV. No-sink scores are
recomputed for a directly matched comparison; compare with original saved
no-sink outputs when those become available. Keep streaming and reset scores
separate. Report CE averaged before exponentiation, paired per-seed deltas,
post2048 and beyond20480 STREAM regions, virtual attention by layer/head/slot,
retained logical KV elements, measured CUDA peak allocation and runtime.
Reset-region slices are global positions and must not be labeled post-eviction.

## Correctness gates

Four local regression tests passed initially. Repeat them on the cluster.
Every real checkpoint must match an independent tokenwise physical-prefix
oracle over2177 TRAINING queries crossing both window sizes. The oracle is
primed with the four training tokens and retains their physical K/V. Compare
captured tensors, hidden states, all logits and target CE; logits atol.003,
rtol.0003; max target CE difference<.003. Preserve thresholds on failure.
Require immutable source/data/checkpoint hashes, finite losses, frozen model
parameters and unchanged captured tensor hashes. Evaluation depends on all
three passing gates; reporting depends on all evaluation tasks completing.

## Deployment and monitoring

Local artifacts: artifacts/alternating-frozen-kv-20261028.
Remote root: /cluster/users/alex116u1/data/alternating-frozen-kv-20261028.
Frozen release contains separate modules and runners; original training and
evaluation jobs/releases are unchanged. New scripts source hpc_runtime.sh.

Run `python hpc/deploy_frozen_alternating.py` once. jobs.tsv and state.json
record CPU preparation, three GPU gates (array throttle1), three GPU seed
evaluations (throttle2), and a CPU report. Inspect output at least20 seconds
after every submission; a job ID alone is not execution confirmation.
No long compute on the login node or local machine. Never duplicate submissions.

A separate30-minute heartbeat monitor follows this test. Inspect real logs,
Slurm accounting, gate proofs and completion markers. Stay quiet on routine
healthy/queued states. Notify on meaningful results, failures or required user
action. Diagnose and fix code failures with a new isolated release; preserve
failed logs and thresholds. Never restart intentionally canceled or unrelated
jobs. If a numerical gate fails, do not bypass it or submit the scoring jobs
without a successful replacement gate. At final completion, verify all finite
loss arrays, target IDs and aggregate computations, collect small artifacts,
compare to original no-sink outputs if available, report findings and delete
this monitor. This is an inference intervention on already adapted models;
it does not establish benefits of training with frozen slots from the start,
long-range retrieval ability, or generalization beyond this reused corpus.
