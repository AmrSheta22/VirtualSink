# 1.4B inference arithmetic diagnosis and continuation

Authorized 16 November 2026: diagnose the stopped 1.4B job and continue.
Original training, checkpoints, failed gates, diagnostics and incomplete outputs
remain immutable. No retraining, new seeds, LR changes or tolerance relaxation.

An earlier two-repeat diagnostic established deterministic failure of the same
mixture-1024-1729 checkpoint at predictions1005 and1139, logit187; maximum
error .0054178238, maximum target CE difference .0001583099. The saved final
checkpoint equals resume step1024. This is not optimizer divergence/corruption.

The proposed correction is evaluation-only: preserve the exact raw virtual and
recent K/V, cache1024 (four virtual+1020recent; transient1025), fixed virtual
RoPE/cache-relative query/recent coordinates and joint softmax, but invoke the
pretrained GPTNeoX combined _attn baddbmm/scaling/softmax/bmm operation order.
The original decoder instead computes virtual and real score products separately.
The frozen parallel training attention/optimizer/data/objective remain byte-identical.
Same-input attention probes and an independent official-HF cached full-logit
oracle test the correction on the unchanged failed checkpoint. CPU regressions
cover1/4/8slots, multiple cache wraps, unchanged parameters and function parity.

Admission requires the unchanged .003 absolute/.0001 relative full-logit tolerance
through1153tokens, finite tensors, a common-natural control check through two
wraps, and fresh read-only qualification of ALL eight final checkpoints. Original
failed qualification remains failed under its original implementation; derived
summaries explicitly preserve historical qualification, original training/source
identity, and unchanged checkpoint hash. Mixed parallel/streaming .01/.001/.001
diagnostic flags remain nonblocking and visible under the original policy.

All methods, including natural/frozen controls, use the same corrected evaluation
backend. Old48development cells are preserved but not mixed with the new decoder;
all120development and360confirmation cells are recomputed on identical original
documents and target IDs. Data/initializers/model and training endpoint schedule
unchanged. No endpoint or hyperparameter selection; immutable complete development
review precedes confirmation. Numerical changes are documented when comparing
with historical410M evaluations, whose original gates already tested official HF.

New immutable recovery release only. No other jobs or PPR files are modified.
Use two one-GPU workers per node, maximum two paired evaluation nodes/phase.
Permit freshly successful comp012/014; comp016 failed two CUDA checks during
this recovery and is excluded again. Exclude recently failed comp015 and
runbook-excluded comp013 (plus historical001/004/005/007/008). No node pinning.
Full stdout after20s and advancing oracle/scoring logs required. No scheduler.

Preserve cumulative original budgets: dev60GPUh, confirmation180GPUh; copy and
reconcile all prior allocation ledgers, including idle reserved GPUs and earlier
attempts. Diagnostic <=0.5GPUh and fresh all-checkpoint qualification <=1.5GPUh;
one bounded replacement pair adds at most0.5GPUh after the comp016 execution
failure; the cumulative gate reservation including1242prior seconds remains
below4GPUh. Audit combined qualification/diagnostic spend against the original4GPUh gate
ceiling before submission. CPUpreparation/review/report <=1h per job. No new
training allocations. Recovered source/data/checkpoint manifests and independent
raw-loss/checkpoint/primary-contrast audit required for final results. Retain all
scientific negative outcomes; no repeated unchanged findings to seek a pass.
