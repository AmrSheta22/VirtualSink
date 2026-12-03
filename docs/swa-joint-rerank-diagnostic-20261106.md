# Joint-normalization rereading — 6 November 2026

The user requested “fix the code and continue” after the fixed10% prototype's
verified diagnostic. Audit found no indexing, gradient or arithmetic mismatch
against that prototype's declared formula. Its10% cap was an explicit design
choice, not a newly discovered implementation bug. This NEW user-authorized
design removes that cap. Earlier sources, evidence and measurements remain valid
and immutable under swa-query-rerank-diagnostic-20261106-r2.

## Operator change and correctness contract

Candidate discovery remains eight local bridges x four older parents per bridge,
restricted outside the CURRENT query's124-token local window, unique union of
at most32 older positions per head. Each current query scores ORIGINAL candidate
keys and reads ORIGINAL values; single Q/K/V/O projections and zero extra
learnable parameters. Stable ties prefer recent positions. All24 layers use the
same predeclared configuration, without eta or a branch-weight sweep.

Local physical scores, selected remote scores and the four frozen KV scores now
compete in ONE softmax. Implemented by merging local-plus-sink and remote
log-partition functions, scaling the original local/sink contribution by
exp(logZ_base-logZ_total), and adding remote exp(logit-logZ_total)*V. This includes
each frozen sink exactly once while allowing its attention mass to change.
No fixed10% remote cap. Empty candidate sets fall back to ordinary local/sink
attention. Preserve fixed virtual coordinates min(position,123)+4 and keys0..3,
and exact canonical NONZERO frozen KV bytes from training, without recapture.

No T*T or P**2 matrices; store T*W bands and chunked candidate tensors. Retaining
older original KV and performing additional selection/QK are real costs. This is
not a streaming KV-cache, memory-saving or optimized speed claim.

A full-candidate control (ALL123 older positions in two-hop support) must match
ordinary physical247 wide SWA with the same fixed sink coordinates. Tests check
direct single-softmax outputs AND gradients, candidate-specific dense references,
no-candidate and W1 edges, native causal outputs and single projection counts.
The full pretrained-model gate compares logits and CE under the same strict
existing tolerances (.003 absolute/.0001 relative logits, CE max<.003), in
addition to the original frozen-decoder gate and eta0 bitwise compatibility.
Full candidates are an equivalence gate, not an extra scientific trial.

## Frozen forward diagnostic

Five arms: ordinary frozen SWA, fixed-coordinate wide SWA, legacy_query_rerank
(old10% anchored formula), query_rerank (NEW joint normalizer), oracle_source
(joint, known source-record positions ONLY at final query within two-hop support).
The oracle is explanatory, never a deployable method or an answer-label oracle.
All are pretrained Qwen2.5-0.5B FP32 on Bibalex K80, zero optimizer updates, no
held-out language-model test evaluation. Natural-text validation blocks2/3 only.

Four FRESH backgrounds, seeds1511/1709/1901/2203 and keys631/853/467/971,
frozen before any new GPU outcomes. Same fixed distances96/160/232/320 and
eight single-token colors, one-token source counterfactuals and missing/near
controls. Per method128 retrieval +128 near +16 missing forwards=272, total1360.
Final-query coverage, actual remote joint attention mass, physical gate and
correct-source weights are recorded separately. Raw candidate lists/weights
are retained for truth0 in each group; summaries cover every counterfactual.

Apply the SAME original predeclared conditional-training rule, without relaxing
thresholds: ordinary/wide/query near>=.75; wide pooled160/232 accuracy>=.75;
query source-color union coverage>=.50; query pooled accuracy improves ordinary
by>=.125 absolute; query validation CE increase<=.02. The legacy arm is a paired
design control, not a new threshold. No mixture/candidate/layer sweeps or probe
training. If the fixed rule fails, stop and report. If it passes, the user has
authorized the previously specified new matched training release: four arms
(ordinary/wide/weak/joint-query) x seeds1729/2718/3141,512 updates each, same
training orders/attention-only FP32/optimizer schedule, unused final blocks
144..207 and new confirmation probe backgrounds, fixed final-step selection.

## Execution and evidence

Active root /cluster/users/alex116u1/data/swa-joint-rerank-diagnostic-20261106-r1;
local artifacts/swa-joint-rerank-diagnostic-20261106-r1. Use Bibalex skill and
hpc/bibalex_remote.py. Source archive/manifest/plan/probe freeze before GPU runs.
Gate then five-method array, max2 simultaneous, same two-hour per-method limit.
Inspect actual advancing application logs, not Slurm RUNNING alone. Do not touch
other-chat jobs, sources or environments. Execution changes require another
frozen release preserving failed evidence and valid completed cases.

Independent collector: `python hpc/verify_joint_rerank.py --collect`; at all-five
completion use `--collect --proof`. It checks all1360 forwards, gains/control
qualifications, actual joint mass arithmetic, sample unique causal candidates,
exact prefix tensors, canonical model/data/source/probe hashes and final decision.
No giant model/checkpoint downloads. FINAL-RESULTS.md and
independent-verification.json are final only when all cases AND remote proofs
pass. Preserve the old fixed-mixture campaign and its stopped monitor.

## Submission and gates

Gate234573 completed6November15:04:31 Cairo.93 tests passed; two optional HF
checks skipped. The original frozen-decoder gate passed(maxlogit0.000252724,
maxCE0.000030041). New full-candidate joint/wide equivalence also passed:
maxlogit0.000175476,maxCE0.000037909. Zero-eta compatibility is bitwise and
the enabled sparse forward is finite. All scientific source files are archived
under this release, with canonical model/data/prefix identity unchanged.

Array234574 has indices0..4 in plan order ordinary/wide/legacy/joint/oracle,
max2 concurrent. Ordinary/wide actually allocatedcomp003 at15:04:56 and were
advancing past208/272 probe forwards by15:07:48. Remaining cases were waiting
on the array limit; no scientific outcome or conditional training decision yet.

At15:10:31 ordinary/wide were complete and locally checked (544 probe forwards;
remote proof deferred until completion). Legacy and joint cases were actually
advancing oncomp003. Joint had43/272 forwards after102.83 probe seconds, with
recent eight-forward batches around17.66s (~2.21s each). Oracle was pending the
array limit. Roughly20–30 remaining minutes for execution and verification is
plausible at this rate, excluding queue delays. No training jobs submitted.

Monitor verify-joint-normalization-rereading follows this NEW campaign and its
unchanged conditional-training rule; it stops after verified completion or
continues the specific authorized matched training if the rule passes. Earlier
fixed-mixture monitors remain deleted. Quiet on healthy unchanged state; report
meaningful failure, required action or verified completion.

At15:25:38 four methods were complete and independently checked with remote
hash proofs (1088 probe forwards); oracle_source was advancing158/272 after
381.41 probe seconds. No execution failures. Joint query validation CE on the
same two blocks improved from3.005431 ordinary to2.979398 (wide2.976744), but
its retrieval remained4/32 at160 and4/32 at232, versus32/32 for wide. These are
partial campaign findings, not a final held-out quality result. All four completed
methods passed128/128 near controls and exact frozen-KV checks. Final oracle
diagnosis and all-five verification remain pending; no training submitted.

## Verified completion

All five methods completed successfully on their first attempt,15:04:57–15:29:57
Cairo (25minutes including scheduling). Independent --collect --proof passed
all1360 probe forwards,1280 retrieval/near rows and80 missing rows, exact frozen
KV buffers and remote source/model/data/result hashes. No scientific execution
failed. Zero optimizer updates; no final-test evaluation or training launched.

Joint routing scored4/32 at both160 and232 (12.5%); the joint source-position
oracle scored32/32 and22/32, pooled54/64=84.375%. Wide scored32/32 at both.
All methods passed128/128 near controls. Joint candidate source-color coverage
was31/32 at160 and9/32 at232, pooled62.5%; any source-record token was covered
in every example. This points to limitations in automatic candidate routing
and head/layer placement, without proving a unique cause. The position oracle
does not use answer labels and is not a deployable performance result.

Joint two-block validation CE2.979398 was close to wide2.976744 and improved on
ordinary3.005431; this is not a held-out quality result. The unchanged training
gate failed its actual-retrieval-improvement condition (0 versus required0.125).
The conditional matched training campaign was not launched. The completed monitor
verify-joint-normalization-rereading is deleted after verification. Artifacts:
FINAL-RESULTS.md, independent-verification.json and compact evidence under the
local release root. Sources and outcomes remain unchanged by later designs.

Following the verified outcome, the user's new “continue” authorizes a separate
candidate-routing diagnostic with an attention-matmul-budget control. That new
release does not revise this failed training gate or silently extend this budget.
