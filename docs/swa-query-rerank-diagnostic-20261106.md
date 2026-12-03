# Query-aware rereading diagnostic — 6 November 2026

The user authorized the proposed forward-only diagnostic before a possible new
training comparison. Existing weak-diffusion experiments and their frozen
sources/results remain unchanged. This release makes zero optimizer updates and
does not inspect held-out language-model test blocks.

## Fixed operator

Reuse each layer's single Q/K/V projection. Compute ordinary local conditional
attention P, physical gate G and frozen source S once. Each current query chooses
eight local bridge positions by P. Each bridge proposes its top four parents,
restricted to positions outside the CURRENT query's local window, within that
bridge's own causal window. Deduplicate the union, at most32 older candidates per
head. Score those original keys with the CURRENT query using ordinary scaled
RoPE QK scores, softmax over candidates, and aggregate ORIGINAL values. Output is
WO[G*(0.9*PV+0.1*remote_read)+S]. Empty candidate sets fall back to ordinary PV.
Ties prefer more recent positions deterministically. All24 layers use the same
fixed configuration. No new parameters, auxiliary loss, temperature tuning or
extra projection. Candidate selection is discrete; selected scores/values retain
gradients in the implemented backend, though this diagnostic disables gradients.

Store T*W local probability bands and chunked candidate scores, never dense P**2
or T*T attention. This is a reset-block prototype, not an optimized streaming
implementation. It requires access to older original KV, and extra selection and
QK work; parameter-free does not imply free computation or a narrow KV cache.

Same pretrained pinned Qwen2.5-0.5B, FP32, exact canonical four nonzero frozen KV
slots from the first training tokens. Every arm pins virtual-query coordinates to
min(position,123)+4 and virtual keys0..3. Ordinary physical window124 (total128),
wide physical247 (total251). Original local gate and sink source are preserved
by reranking and injected only once. No change to the running sources of other
experiments; no other jobs are modified or cancelled.

## Five diagnostic arms and fresh inputs

Ordinary frozen SWA, fixed-coordinate wide SWA, prior weak-all eta0.1 diffusion,
query_rerank, and an explicitly non-deployable oracle_source control. The oracle
replaces candidate slots with the known SOURCE RECORD POSITIONS, not an answer
label, only at the final query and only within two-hop support. It is explanatory
and excluded from the training decision. Intermediate queries use ordinary
candidate discovery even in the oracle. Its validation loss uses ordinary
query_rerank because natural-text validation has no oracle source span.

Frozen probe: four NEW prose backgrounds, seeds607/809/1009/1201, item keys
617/829/419/953, distances96/160/232/320, eight single-token color alternatives.
Within each group, counterfactual inputs differ at exactly one source token.
Each model evaluates128 retrieval inputs,128 near-copy controls and16 missing
inputs,272 forwards total, plus two language-model validation blocks2/3. No probe
training and no final-test evaluation. Distance320 is outside a single layer's
two-hop support, not the entire stacked decoder's support.

Record normalized candidate log-probabilities, full-vocabulary correct-token
log-probability, candidate/full gains against the same missing input, near-copy
qualification, and per-layer/head candidate coverage/source weights. Candidate
lists and weights are retained for truth0 in each retrieval group; compact
coverage summaries are retained for all retrieval counterfactuals. Coverage of
the color token and of any source-record token are reported separately. Coverage
is not a claim that the source is causally used by the whole model.

## Predeclared decision, before any GPU outcome

A NEW training release is warranted only when ALL conditions hold:

- Ordinary, wide and query-rerank near-copy accuracies each>=0.75.
- Wide retrieval accuracy at distances160/232 pooled>=0.75.
- Query-rerank source-color coverage (union over final-query layers/heads)
  at160/232 averaged over counterfactuals>=0.50.
- Query-rerank retrieval accuracy at160/232 exceeds ordinary by>=0.125 absolute.
- Query-rerank mean validation CE on blocks2/3 increases by<=0.02 versus ordinary.

No changing eta, candidate counts, placements, thresholds or probes after seeing
outcomes. If the gate fails, report the failure and oracle diagnosis; do not
launch a training sweep. If it passes, freeze a new release for ordinary/wide/
weak/query controls x three paired seeds, the existing fixed512-update budget,
fresh final-test blocks144..207 and fresh confirmation probe backgrounds. Those
training jobs are not submitted by this diagnostic deployment.

## Verification and execution

Independent dense tiny reference checks actual candidate sets, deduplication,
causal boundaries, exact outputs and Q/K/V/sink gradients. Further tests cover
eta0 bitwise native compatibility, immutable prefix and parameter count,
future-token independence, deterministic ties, empty sets, oracle scope and fresh
probe counterfactual isolation. Original frozen-decoder parity gate remains
strict. Run CPU tests locally; full model/GPU work only in Slurm via Bibalex skill
and hpc/bibalex_remote.py. Every batch sources hpc/hpc_runtime.sh.

Active root /cluster/users/alex116u1/data/swa-query-rerank-diagnostic-20261106-r2;
local artifacts/swa-query-rerank-diagnostic-20261106-r2. Source manifest, archive,
plan and probes freeze before submission. Gate then five-method array with max
concurrency2, two-hour per-method execution limit. No outcome-driven extra budget
or easier OOM retry. Execution fixes require a new frozen release, preserving
failed evidence and any scientifically valid completed controls.

Independent reporting must reconstruct all1360 probe forwards (1280 scored
retrieval/near rows plus80 missing rows), control qualifications, CE/PPL arithmetic,
coverage and gate arithmetic, source/model/data/probe identity and exact final KV
buffers. No full logits or model checkpoints are downloaded. Do not infer actual
execution from Slurm RUNNING alone; inspect advancing application logs/progress.

## Execution repair

Original r1 gate234345 failed before model/probe evaluation: PyTorch1.12.1 does
not expose the stable keyword through torch.argsort. Six new tests caught this;
78 other tests passed, two optional HF checks skipped. Dependent array234346
was cancelled without starting any scientific case. Its source archive, plan,
manifest and logs remain immutable. New r2 replaces the two stable argsort calls
with the equivalent supported torch.sort(stable=True).indices API. Deterministic
tie policy, candidate selection, eta, evaluation and decision budgets are
unchanged. No valid scientific outcome is dropped or duplicated.

Corrected gate234354 completed6November12:34:14 Cairo:84 tests passed, two
optional HF checks skipped. Strict original frozen-decoder gate max logit error
0.000252724 and max CE error0.000030041; zero-eta reranking is bitwise ordinary
SWA, and full-size enabled reranking is finite. Array234355 runs five methods,
limit2. Indices0/1 (ordinary/wide) allocatedcomp003 at12:34:26; the remaining
three cases wait on the array limit. Actual probe progress must be verified.

Independent collector/verifier: `python hpc/verify_query_rerank.py --collect`
during execution and `--collect --proof` once all five finish. It emits a partial
record until all cases and remote proofs pass, then FINAL-RESULTS.md and
independent-verification.json with the exact predeclared training decision.

At12:39:26 Cairo ordinary/wide completed their272 probe forwards and passed local
row arithmetic, canonical assets and frozen-buffer checks (remote proof deferred
to all-five completion). weak_all was advancing; query_rerank had18/272 actual
probe forwards at about2.13 seconds each. Oracle remained pending the array
limit. About15–25 more minutes of execution/verification is plausible at that
rate, excluding queue delays, with no final scientific conclusion yet.

Heartbeat verify-query-aware-rereading-diagnostic follows the frozen campaign,
reports meaningful failure/recovery/completion and applies the fixed decision.
It stops after a verified diagnostic failure of the training gate, or continues
the specifically authorized matched training release if all conditions pass.

## Independently verified completion — 6 November

All five r2 methods completed successfully on their first attempt. Array execution
ran12:34:26–12:51:23 Cairo (16m57 including scheduling); no r2 case failed or
required a workload change. Independent collection with remote source/model/data
and result-file hash proofs passed all1360 probe forwards:1280 retrieval/near
rows plus80 missing rows. Exact final frozen KV tensors match the canonical
buffers in every case. Zero optimizer updates and no final-test evaluation.

At distance96 all methods scored32/32. At160 and232 ordinary frozen SWA, weak
diffusion and query reranking each scored4/32 at each distance (12.5% chance).
Wide SWA scored32/32 at both. The source-position oracle scored5/32 at160 and
4/32 at232, pooled9/64=14.0625%. At320 all scored4/32. Every method passed all
128 near-copy controls.

Query-rerank source-color coverage across final-query heads/layers was32/32
at160 and30/32 at232, pooled62/64=96.875%. At least one source-record token was
covered on every remote example. The oracle covered the source color on64/64,
with substantially greater mean source attention weights, but little accuracy
improvement. Candidate omission alone therefore does not explain the failure.
This does not isolate head/layer relevance, branch scaling or normalization,
pretrained compatibility, or any unique downstream mechanism. A position oracle
under a fixed10% branch is not a perfect output oracle or an upper bound on what
training could achieve.

The fixed training decision failed ONLY its required retrieval improvement:
actual0.0 versus required>=0.125 absolute. The other checks passed: near minimum1,
wide remote accuracy1, source coverage0.96875, and validation CE increase
-0.000707865 (blocks2/3 only, not a held-out quality result). Consequently the
conditional matched training campaign was NOT launched. No eta/candidate/layer
tuning or extra arm was added after outcomes.

Final local artifacts: FINAL-RESULTS.md and independent-verification.json under
artifacts/swa-query-rerank-diagnostic-20261106-r2, with compact raw evidence,
remote-proof.json and preserved r1 recovery provenance. The completed monitor
verify-query-aware-rereading-diagnostic is deleted after the verified report.
