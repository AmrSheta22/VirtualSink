# Fixed-sink SWA reader: local, oracle and direct retrieval

Freeze before any new GPU outcomes. User requested exactly three arms and no
sinks-off ablation. MOHESR release `ppr-swa-reader-20261109-r1`. This development
diagnostic asks whether correct remote reads solve the task and how much answer
quality is lost through autonomous selection. No PPR, training or confirmation
run is included.

## One question, three fixed arms

| Arm | Background/context | Question and answer |
|---|---|---|
| Local | SWA128 + original frozen sinks | Same SWA128 + sinks; no remote blocks |
| Oracle | Identical SWA128 + sinks | Same backbone plus the two correct evidence blocks |
| Direct | Identical SWA128 + sinks | Same backbone plus two autonomously selected blocks |

Use the existing seed1729 uptrained Qwen2.5-0.5B checkpoint and the original
frozen raw KV tensors (never recaptured). Real RoPE remains at physical absolute
positions. Sink keys use positions0..3 and sink queries `min(p,127)+4`, unchanged
from the original architecture. Four sink slots, 128 real local tokens, all24
layers and identical weights/prompt/candidate/generation rules in every arm.

Remote reads are enabled at EVERY question/answer query in layers16..23 (zero
based), identically for oracle and direct. Other layers remain local. This keeps
the earlier upper-eight-layer routing convention while repairing the earlier
oracle/direct layer mismatch. There are exactly TWO GLOBAL blocks per query
and layer, shared across all heads and KV groups:64 unique real remote tokens.
Blocks must be complete, query-time available and wholly outside the physical
local window. One joint softmax covers local, remote and the original four sinks.
There are no extra gate biases. Oracle metadata only selects its two block IDs;
direct scoring receives no evidence IDs, entity strings or answer labels.

Direct selection is fixed exact token-max cosine scoring on current raw Q/K.
For each block take the maximum cosine over its32 keys and all query heads,
matching each head to its own GQA key group; then maximum over groups yields a
single global block score. Stable lower-ID tie breaking, top2 distinct blocks.
Refresh per query at each intervention layer, no block-first stale query and no
averaging of query vectors. No selector/pair heuristic/aggregation is swept.

Context construction uses ONLY causal SWA plus original sinks in every layer;
no historical semantic remote reads or full-attention background encoding.
For each input build that common context once and deep-copy the exact HF cache
(including raw keys) for each arm. Question tokens are processed after this
prefix, causally. Verify that all arms leave the shared cache unchanged and
record a common context-cache SHA. Shared context computation is an execution
optimization; include its construction cost when reporting each arm's latency.

## Fixed development cases and endpoints

Reuse all12 backgrounds from `ppr-clean-readout-20261106-r1/development.json`:
four each for color bridge, multi-token phrase bridge and code lookup. Both
counterfactual labels and BOTH fact orders, neutral distractor condition,
distance6144 and query phase23. This is48 input cases × three arms =144 forwards.
No new outcomes determine the cases. The paired benchmark generator/positions
are preserved; no distractor or distance effect is estimated from this focused
slice. It is reused development data, not a sealed confirmation or novel-task
generalization test. All task families and both orders are reported.

Keep the fixed8 canonical complete-sequence candidates, gold sequence/token
NLL (answer plus newline), unrestricted greedy generation with16-token cap,
newline/EOS termination and at most two leading blank lines. Retain strict and
the previously registered normalized whole-answer accuracy, raw IDs/text,
truncation and intermediate-alias outputs. No post-hoc answer extraction.

Primary hypothesis: oracle retrieval improves far generated whole-answer
accuracy over the local baseline. Register a minimum useful difference of5
percentage points; report its paired95% interval rather than calling execution
success scientific support. The main secondary comparison is oracle minus
direct generated accuracy. Also report all forced-choice/NLL comparisons and
absolute oracle performance by family/order. A positive oracle-local difference
alone does not mean that the oracle solves a task with low absolute accuracy.

Average labels and orders WITHIN background, then use a stratified paired
background bootstrap with equal task-family weights and10,000 fixed-seed draws.
There are12 independent backgrounds, not144 independent replicates, and only
one existing training seed. Intervals are exploratory and conditional on this
checkpoint. Per-family results have only four backgrounds. Do not hide a failing
task using the pooled mean. No new task-accuracy cutoff or automated next run.

Record per-layer/head/question and generated-token sink/fact attention, selected
block IDs, evidence coverage, both-block coverage, direct evidence ranks and
softmax-of-content-score evidence mass (explicitly not calibrated probability).
Reconstruct sparse attention output at recorded queries within the fixed
combined atol=rtol=1e-4. Candidate teacher-forcing calls retain their true router
work/cost, but are kept separate from question/generation selection summaries.

## Validation, budget and interpretation

Before outcomes run independent dense-mask versus gathered-SDPA checks, causal
candidate/remote/local exclusion, exact token-max/head aggregation, global-two-
block budget, background invariance, and cache/fork tests. On the real GPU model,
compare parallel versus incremental question suffixes for all three arms using
non-scored synthetic tokens, with combined atol=rtol=1e-4. Source/model/prefix/
input mismatch, nonfinite values, unavailable reads or missing cases are execution
faults. Attention reconstruction discrepancies are recorded transparently; do
not relax tolerances after results. None of these checks establishes task success.

At most3 GPU-hours total on MOHESR, including startup tests and any execution
recovery, charged to StageA's12-hour pool. Prior allocation is12,115 seconds;
this study's allocation cannot exceed10,800 seconds. One execution-fault
recovery may use the remaining amount in a new immutable release, preserving
the failed release. Do not recover from a scientific negative by changing the
protocol. No automatic PPR, hyperparameter search or confirmation access.

The reader uses an independent HF transformer/cache with gathered math-SDPA,
not an optimized sparse FlashAttention deployment. Count shared-context and
question construction, all historical-key scans, candidate/generation cost,
peak allocation and persistent raw-K/rotated-K/V bytes. Historical KV remains
GPU-resident; no bounded-memory or optimized-serving claim. Execution-time
totals include diagnostic overhead; the complete job elapsed time is retained.

If oracle performs well and direct lags, test direct versus one-hop versus PPR
next under this SAME architecture and budget. If both perform well, prioritize
efficiency and independently registered harder cases. If oracle remains weak,
investigate competence or sparse reading before routing complexity. All numerical
outcomes remain visible; no binary threshold replaces that diagnosis.
