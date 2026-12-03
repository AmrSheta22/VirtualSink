# Temporal PPR versus strong direct retrieval: version 3

Registered 6 November 2026, Africa/Cairo, before any new-model outcomes. This
replaces the research direction, not historical protocols, sources, checkpoints,
jobs, monitors, or results. Frozen release root: `ppr-clean-rebuild-20261106-v3`.
Version1 is preserved, unsubmitted: a connection timeout preceded remote setup;
static review then caught a semantic-reference configuration mismatch. Version2
repairs that execution check without changing scientific endpoints or gates.
Version2 job14099 passed8 tests then failed before scientific scoring because the
pinned historical attention lacks frozen_position_window. Version3 uses the
historical window_size fallback, adds a regression test, and charges the23-second
failed allocation to StageA. It is the ONE permitted execution recovery. Original
attempt logs/source/zero scientific observations remain intact.

## Evidence and current investment decision

Read `research-audit-20261106.md` first. Its anchored-study status is superseded:
the completed anchored study has 576 observations, 12 backgrounds, one shared
wider-SWA-trained Qwen2.5-0.5B checkpoint, and no new training. Direct raw/cosine
token-max each scored 20/96 forced-choice answers. Free pair selection scored
15/96 and 17/96; preserving rank one scored 18/96 and 21/96. All four paired
background intervals for preservation versus free/direct included zero. Best
unrestricted next-token accuracy was 19/96. These are exploratory results.

The earlier token-max study's cosine 19/96 versus 12/96 semantic/PPR is a modest
direct-retrieval lead. Its oracle 75/96 forced-choice versus 31/96 unrestricted
next-token answers exposes a readout gap. Neither observation establishes PPR.
The original pilot compared unequal gate policies; matched ungated additional
test CE favored SWA (2.810329), semantic (2.820599), then PPR (2.832623).

The distractor-versus-neutral gaps in the earlier token-max, anchored, and their
shared generator's follow-ups cannot identify distractor effects: distractors
always used evidence blocks 64/128; neutral used 61/126 or 63/127. Historical
outcomes remain valid observations of those combined conditions. This is not a
reason to relabel, pool, or overwrite them. Candidate membership, same-group
joint coverage, actual attention mass, and correct reasoning are different
quantities. Hash/finite/replay checks establish execution identity, not efficacy.

**Decision now: pause additional PPR complexity and PPR-specific training.**
Spend only the bounded qualification/direct-retrieval replication budget below.
Preservation is a bounded ablation, not a general rule. Do not add more pair
weights on the repeatedly inspected color template. PPR earns one subsequent
matched test only if competence and direct-retrieval prerequisites pass.

## One primary hypothesis and staged limits

Primary hypothesis: on the new, sealed confirmation suite, multi-hop temporal
PPR improves **unrestricted generated-answer exact match by at least 5 absolute
percentage points** over the strongest development-selected direct retriever,
with identical checkpoint, features, common graph, visibility, gates, two remote
32-token reads per KV group and 128 local tokens. The confirmatory endpoint is
the paired mean of background means, with equal task-family weights. Require a
two-sided 95% paired background interval entirely above zero AND a point gain
at least 5 points. Forced-choice, answer NLL, ranking/coverage are secondary.
For this version the inference is explicitly conditional on training seed 1729.
Any claim across training must replicate the frozen comparison on three genuinely
independent training seeds (1729,2718,3141), crossed with the same backgrounds,
with equal data/updates/objective/rate-selection opportunity for all methods.
Those trainings are NOT authorized by this release's budget and are not simulated
by data seeds. Both background and seed axes must then be resampled.

Stage A, **the focused next experiment**, has at most 12 A100-MIG GPU-hours,
including startup, index construction, qualification, and replays. No training.
Twelve independent new backgrounds (four per task family), 16 factorial cells
per background and two balanced counterfactual labels: 384 prompts per policy.
All 8 answer candidates are scored as complete sequences, regardless of their
length. Selection uses raw summed sequence log probability, with per-token NLL
also reported. Answer terminator is a newline; unrestricted greedy generation
is capped at 16 new tokens, with the cap and truncations reported. Normalize
only surrounding whitespace and case, never substring-match a target.

First run the fixed 72-row qualification screen: 12 backgrounds x 2 labels x
3 controls. Its cell is always far distance6144, value-first, phase23, neutral.
Controls: full attention with the same adapted weights/frozen KV, whole-question
oracle (both facts at every eligible question token, all layers), and a near-copy
control (repeat both records before the question, same sparse semantic model).
Full attention is a task/readout control with more reads, not a budget-matched
router. If full and near-copy are each below 75% generated accuracy in ANY family,
stop Stage A as unqualified; retain every observation, no post-hoc task dropping.
If either reaches75%, continue all families and report full/oracle/near outcomes
together. This permissive screen is not proof of model competence; the complete
development analysis must still report per-family limitations. A base pretrained
full-attention or stronger instruction-model follow-up needs a new registration
if these controls fail; no model fishing or confirmation unsealing.

Development direct arms: `mean_stale`, `max_stale`, `max_refresh`,
`headmax_refresh`, `quest_refresh`, `representative_refresh`. First two reproduce
the old head-averaged/first-token feature choices; no bitwise replication of the
old benchmark is claimed. All arms share the same causal semantic context
prefill, four frozen KV slots, layers0–15 semantic and layers16–23 intervention
over the ENTIRE question and generated/teacher-forced suffix. Select the direct
arm by generated accuracy, ties by sequence NLL, then measured latency, then
fixed listed order. Gate off everywhere; same two remote reads. Refresh means
use the CURRENT token's query, never the last query of a future block. Stale
means use the first query of the CURRENT block, saved causally in the cache.

Continue to a PPR comparison only if direct token-max replicates a positive
forced-choice difference over mean_stale without a negative generated-answer
difference, and at least one competent control is >=75% generated per family.
Development is exploratory, with all arms retained. The few qualifications and
384 forward variants do not become independent replicates.

Stage B has at most12 further GPU-hours, no training, using ONLY development.
One common available-prefix graph: vertices are all historical completed remote
blocks, query outgoing edges to16 highest direct scores, historical content
outdegree8. Features are finalized at block completion. Compare direct, one
historical expansion, and PPR K in{2,4,8}, restart alpha=.15 fixed. Do not sweep
alpha, gates, seeds, or pair weights. Direct is the first hop out of the virtual
query node; one-hop is alpha*r+(1-alpha)*P_hist^T*r. Literal PPR uses one-hot
virtual-query restart; report finite-K residuals, not convergence claims.
Use the SAME graph/index/features/candidate universe for every method; rank all
eligible historical vertices, not a more generous oracle-selected PPR pool.
An advantage over weak mean retrieval does not count if strong direct wins.

Test monotone-backward and prefix-restricted historical graphs as a prespecified
development diagnostic; both fact orders are crossed. Prefix graphs can traverse
older->newer historical blocks only when both endpoints and edge features were
available at the current query. Construct/top-k from the eligible prefix FIRST;
masking a global top-k afterward is invalid. Never symmetrize a global graph.
Select ONE graph and K using development generated accuracy (same tie rules).
Require >=5-point development generated gain and no >.05 token-NLL regression
before unsealing. Failure stops PPR investment in this checkpoint/task regime.

Stage C: at most48 GPU-hours, 128 independent confirmation backgrounds, stratified
43/43/42 across the three families; all16cells and two labels stay within a unit.
Run ONLY the selected direct, one-hop and selected PPR. No interim selection,
success stopping or task exclusions. Confirmation entities/background seeds are
disjoint from development and every historical set. Confirmation is not generated
or evaluated by the default commands; its seed rule/source hash is committed.
Before opening, require development paired-SD power bound
ceil((1.96+.84)^2*sd^2/.05^2)<=128; otherwise stop as underpowered within budget.
Do not shrink the suite to fit runtime. If projected completion exceeds48hours,
stop before unsealing and register a new feasible design. A budget failure after
opening leaves an incomplete, inconclusive study, never a favorable subset.

The combined cap is72 GPU-hours and one campaign, not an unlimited sequence.
Wall-clock queueing is reported separately. At most one recovery attempt for a
documented execution fault; keep attempts separate, count both against the cap.
No scientific thresholds may change during recovery. No per-forward confidence
intervals. Resample complete backgrounds with all factor/label variants intact,
stratified by family. With three training seeds, additionally resample paired
seeds. This release includes a one-checkpoint analyzer and crossed-seed support;
report code must not label exploratory Stage A intervals confirmatory.

## Benchmark and router diagnoses

`ppr_clean_benchmark.py` generates matched distractor/no-distractor variants from
one base token array. Only designated32-token distractor slots differ. Evidence
slots/entities, query tokens/start/phase and target label are identical within a
pair. Two distances, both relation/value orders, and phases0/23 are fully crossed
within every background. Jitter and content seeds are independent of factors.
The full suite extends color tracing to novel entities, multi-token access
phrases, and code-style two-table lookup. These are synthetic families inspired
by retrieval/tracing evaluation, NOT official RULER scores or natural-document
generalization. A later document/code repository holdout must split by source
document/repository, with scored evidence, before broad external-validity claims.

Feature diagnostics compare mean queries with per-head scoring before reducing
head scores (mean_score and max_score); selected blocks are still shared within
a KV group, so per-head aggregation does not multiply the read budget. Compare
mean keys, exact token-max, two-vector coordinate min/max page bounds, and four
representative token keys. Exact scans include all historical keys and cost.
Quest-style bound here is RAW score only; it is not a bound for normalized
cosine keys. The representative variant uses following queries ONLY within the
same completed block to choose keys, then max scoring; it is an InfLLM-inspired
adaptation, not the paper's full local-window scoring/offload/position scheme.

Relevant primary sources: [Quest](https://arxiv.org/abs/2406.10774) stores page key
min/max to estimate query-dependent criticality; [InfLLM](https://arxiv.org/abs/2402.04617)
selects representative keys using local query interactions and offloads memory;
[RULER](https://arxiv.org/abs/2404.06654) adds tracing and aggregation to retrieval.
Their results motivate controls; they do not predict gains for this checkpoint.

Complementary retrieval is a separate development diagnostic AFTER direct
replication: oracle-first/autonomous-second and autonomous-first/oracle-second,
plus both-oracle and autonomous/autonomous. The first oracle reads the relation,
even when it is older. A content-informed second query should use token queries
from a causal reread/update of the first block with the current question context,
not an arbitrary weighted mean of static block features. Count two searches,
the extra first-block read and update FLOPs/latency; either allocate this same
budget to direct/PPR controls or report it as an unmatched mechanism diagnostic.
No learned scorer is introduced here. If learning is proposed, preregister direct
evidence-labelled listwise/contrastive supervision or a teacher distribution on
training-only data and test nonzero scorer gradients. Ungated hard top-k gives
no relevance-selection gradient merely because attention Q/K receive gradients.

For each graph hop/top-k report evidence probability (normalized over eligible
historical nodes, query restart mass separately), ranks, recall/joint coverage,
top-k Jaccard between K and K+1, residual L1, answer metrics. Include mean versus
head-aggregation/stale-versus-current matched-state rank diagnostics separately
from live trajectories. Oracles change hidden states and are not exact upper
bounds on an unchanged autonomous trajectory.

## Complete-system accounting and storage contract

This release retains all historical token KV on GPU and may retain query features
for diagnostics. It is **finite-context sparse attention, not bounded-memory
streaming**. Report actual persistent KV/Q/index bytes and peak allocated/reserved
GPU bytes, not just selected tokens. Exact token-max scans N historical tokens
per routed query; all-query scans remain quadratic. Query batching limits workspace,
not total work. A reference full-attention control may use chunked FP32 matmul;
do not present its latency as an optimized FlashAttention baseline.

Count prefill/context route computation, key/query feature capture, index build
and incremental updates, graph construction, every historical-key/index scan,
ranking/PPR, sparse attention, generation, transfers, and cache writes. Stage A
records end-to-end synchronized times and persistent/peak bytes; Python diagnostic
overhead is included, so these are not production-serving speed claims. Candidate
teacher forcing and cached generation are evaluated separately; count both.
Input-token transfer bytes are recorded. Exact D2H diagnostic-transfer accounting
and optimized index/update profiling remain missing; no complete-system efficiency
claim is permitted from this reference harness. This limitation cannot be excused
by presenting attention-only timing.

Before ANY bounded-GPU-memory claim, implement and measure this separate storage
contract: CPU pinned archive of all evicted block KV; GPU local128 plus active2
blocks/group plus fixed-capacity LRU64blocks; CPU representative index (or a
budgeted GPU shard); transfer both K and V on misses; eviction at block completion;
no silent retention of full GPU Q/K/V. CPU/archive/index grows with stream length,
so even that is bounded GPU working memory, not bounded total memory. Measure
transfer bytes/stalls and residency after each update; compare cached logits with
the resident reference across wraps. This is specified, NOT implemented here.

## Deliverables and status

New modules only; historical frozen releases remain untouched. The evidence
ledger is reconstructed from saved reports and exact score files. New benchmark
tests concern factor pairing, leakage, causality, summaries and accounting; their
passing status is not scientific confirmation. Stage A qualification is the only
initial GPU submission. Full replication and Stage B/C require their stated
gates, not an informal decision after viewing confirmation outcomes.
