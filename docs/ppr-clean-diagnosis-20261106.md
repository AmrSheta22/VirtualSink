# Diagnosis and next decision — 6 November 2026

**PPR does not currently deserve additional architecture or training investment.**
The justified next spend is a bounded test of task competence and direct retrieval
on a repaired benchmark. PPR earns a subsequent matched comparison only if those
prerequisites pass. The full preregistration is
[ppr-clean-rebuild-20261106.md](E:/repos/VirtualSink/docs/ppr-clean-rebuild-20261106.md).

This diagnosis incorporates the completed anchored study, which was pending in
the audit. The new [historical evidence ledger](E:/repos/VirtualSink/artifacts/ppr-clean-rebuild-20261106-v3/historical-evidence.json)
independently reconstructs all 1,344 saved token-max/pair/anchored scores and checks
their saved score hashes and reported aggregates. It also reconstructs the
distractor/position confound from both datasets. These are execution/evidence
checks, not additional scientific replications.

| Finding | What it supports | What it cannot establish |
|---|---|---|
| Matched ungated additional test CE: SWA2.810329, semantic2.820599, PPR2.832623 | The original positive attribution did not survive matched controls | Long-distance PPR after a genuinely matched adaptation budget |
| Prior token-max cosine19/96 choice,18/96 next-token, versus semantic/PPR12/96 choice | A modest token-level direct-content signal on12 backgrounds | A PPR benefit, broad retrieval competence, or generated multi-token accuracy |
| Anchored raw18/96 and cosine21/96 choice; direct raw/cosine20/96 each | Rank-one preservation partly repairs the free pair selector | Improvement over strong direct retrieval; paired intervals include zero |
| Prior full block oracle75/96 choice but31/96 next-token | Access and readout need separate controls | 78% deployable generated-answer accuracy |
| Old distractors always64/128, neutral61/126 or63/127 | Combined condition difficulty differs | A causal distractor effect |

The shared generator caused the confound to persist into the anchored follow-up.
New seeds alone did not repair its experimental design. Likewise, all long-distance
studies use one common wider-SWA-trained checkpoint; they do not establish an
architecture comparison after equal method-specific training.

The repaired development set has12 new independent backgrounds across color
tracing, multi-token phrase tracing, and code-style lookup. Each background has
the complete distractor x distance x fact-order x query-phase factorial and two
counterfactual labels, giving384 prompts per direct policy. Distractor pairs differ
only inside explicit32-token distractor slots. Distance denotes the geometry to
the earlier of the two evidence blocks (with independently seeded jitter); swapping
fact order changes which semantic role occupies each position. Actual evidence
positions and per-token eligibility are recoverable from the immutable dataset.
This is a new synthetic benchmark, not official RULER or natural-code evaluation.

The first experiment is a72-row competence screen: full attention, whole-question
two-fact oracle, and near-copy access. All report complete-sequence forced choice,
unrestricted generated answers, answer NLL, truncation, runtime and storage.
If both full and near controls fail the registered75% generated threshold in any
task family, stop before the direct/PPR answer comparisons. Keep failed tasks;
do not create a favorable subset. A stronger-model task control would then be a
new registered follow-up, not retrospective model selection on confirmation.

If competent, replicate mean versus exact token-max, then current-query/per-head
and compact-summary alternatives under the same two-block read budget. An
unrefreshed first query can be stale at phase23; averaging query heads can erase
head-specific matches. Those are hypotheses now testable independently of PPR.
Representative and min/max indexes are explicitly scoped adaptations of InfLLM
and Quest, with index/scan costs included rather than borrowing their published
serving-speed claims.

Only then test direct, one expansion and finite-K PPR on a common prefix-available
graph, with both fact orders, identical gates/features/checkpoint/read budgets.
Primary success requires at least+5 points in generated exact match and an interval
above zero on sealed confirmation backgrounds. Current query-time availability
allows both directions among already observed blocks; a global symmetrization
does not enforce that rule. Oracle-first/second controls and content-informed
rereading are registered development diagnostics, not already successful methods.

The serving question remains open. This harness retains all historical Q/K/V;
it has no bounded-memory streaming claim. It records end-to-end diagnostic cost,
cache/index bytes and scans. Optimized serving, complete transfer-byte profiling,
and the registered CPU-archive/GPU-LRU storage policy are still unimplemented.
No efficiency advantage may be inferred from sparse attention counts alone.

Confirmation remains ungenerated and unevaluated. All development intervals must
cluster entire backgrounds; any training-seed claim requires separate trained
replicas, not more label variants. The campaign's fixed caps are12 GPU-hours for
qualification/replication,12 for gated PPR development,48 for gated confirmation.
Failure to qualify, exceedance of compute/power limits, or failure to beat strong
direct retrieval ends this PPR line in the tested regime. A negative result is a
valid decision, not a prompt to expand the search indefinitely.
