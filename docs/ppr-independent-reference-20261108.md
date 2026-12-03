# Independent long-context implementation audit — 8 November 2026

Purpose: determine whether the observed near/far answer gap can be reproduced
by an independent transformer/cache/attention implementation. This is a software
diagnostic, not a PPR efficacy experiment and not a new75% task qualification.
User authorized this comparison after the failed task/readout screens. Preserve
all earlier sources, scores, stops and confirmation isolation.

Freeze this protocol before running the diagnostic. Root:
`ppr-independent-reference-20261108-r1`. No training, prompt changes, candidate
selection, metric adjustment or new confirmation inputs. Use all48 archived
full_attention/near_full_attention cases from the readout amendment:3 families x
4 backgrounds x2 labels x2 near/far controls. They are12 background units and
one existing training checkpoint, not48 independent scientific replicas.

## Independent reference and limits of independence

Load Hugging Face Qwen2ForCausalLM with Transformers4.51.3 and copy every shared
state tensor exactly from the already verified frozen native checkpoint. Reject
unexplained missing/extra tensors. Use HF decoder layers, RMSNorm, FFNs, RoPE,
DynamicCache, and LM head. Only attention needs an adapter for the four existing
immutable virtual KV slots, since ordinary HF lacks that mechanism.

The adapter does NOT call the native decoder, rotate, frozen_scores,
joint_attention, sparse kernel or router. It independently uses HF RoPE and
torch SDPA: physical keys keep ordinary positions; four zero-key SDPA slots use
the independently computed sink logits as additive biases, with frozen values.
Sink query position=min(real_position,127)+4; sink key positions0..3. SDPA math
backend, FP32, TF32 off, dropout0, deterministic runtime. Query chunk64 limits
attention workspace, not total compute. Historical KV remains resident.

The HF framework and PyTorch primitives are shared dependencies, so agreement
does not prove every library/hardware component correct. The special-sink
adapter is new code requiring its own controls. Official reference API/source:
[HF Qwen2 v4.51.3](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2/modeling_qwen2.py).

## Checks and diagnostics fixed before outcomes

1. CPU tiny-model tests: adapter with sinks disabled versus untouched HF, cached
   versus packed decoding; nonzero sink attention versus an explicit dense
   formula; future-token invariance; mutation isolation of cache forks; finite
   logits; fabricated discrepancies and NaNs must be reported/rejected.
2. GPU ordinary-attention bridge on the first archived far case of each family,
   fixed by background ID/label order: untouched HF versus adapter with sinks
   disabled, at8K prefill and three fixed continuation tokens123,456,789. This
   tests the adapter against ordinary HF without changing primary sink-enabled
   case definitions. Record all discrepancies; no favorable case selection.
3. For ALL48 sink-enabled cases compare the entire vocabulary vector at8K
   prefill and at every step of the ARCHIVED generated-token history. Force the
   same history in both engines. Require native argmax to reproduce archived
   greedy tokens for exact replay; record any replay failure without hiding it.
   A different HF argmax is a measured discrepancy. If any occurs, additionally
   run HF autonomous generation up to the same16-token limit and store its text.
4. Compare all eight canonical candidate sequence log probabilities, forced-choice
   decisions, gold sequence/token NLL against both fresh native and archived
   values. Preserve canonical newline targets and raw generation/strict/normalized
   scoring exactly as registered in the parent release.
5. Capture the last-token layer input and after-attention residual from each
   independent stack. Report first differing boundary and maximum differences
   for prefill/generation. For the three fixed far bridge cases, independently
   recompute a full sink-enabled prefix at generation steps1 and last, comparing
   it with cached logits from BOTH engines. This tests8K caching beyond the
   earlier short-context consistency check and covers a block wrap when present.

Numerical comparison tolerance is registered as atol=rtol=1e-4, unchanged from
short-context checks. This is a diagnostic tolerance, not a task-accuracy gate.
Always report absolute/RMS logit error, normalized tolerance violations, argmax
agreement, reference top-two margin, KL divergence and gold-token NLL differences.
Small numerical differences near an argmax tie are not automatically a semantic
implementation defect. Exceeding tolerance is recorded even if text agrees.
Nonfinite state/logits, missing weights, provenance errors and missing cases
are execution failures. Numeric/text disagreements are outcomes to diagnose,
not reasons to silently discard cases or relax tolerances.

If both implementations agree on the wrong generated outputs and candidate NLL,
the data support reproducible model/task/readout behavior under this precise
frozen-sink setup; they do not validate sparse routing or show PPR success/failure.
If they disagree materially, identify the earliest differing layer/cache step
and repair in a new release; retain the archived disputed outcomes and label
their interpretation unresolved. No75% competence criterion is used here.

## Compute, reporting and stop rules

At most3 GPU-hours TOTAL for this diagnostic, including setup/CPU tests, ordinary
HF bridge, both engines, candidate scoring, full-prefix repeats and reporting.
Charge to the original12-hour StageA pool with2,600 seconds previously used.
One execution-fault recovery may use ONLY the remaining diagnostic budget and
must have a new immutable attempt root. No automatic PPR/confirmation continuation.
Record library source hashes, environment versions, shared tensor identity,
frozen-prefix identity, exact input hashes, archived score-file hash, per-case
timing and peak memory. Keep partial cases if stopped; incomplete is inconclusive.
No optimized-serving or bounded-memory inference claim. Report an interpretable
case table and a clear bug-versus-reproducible-behavior conclusion, with limits.
