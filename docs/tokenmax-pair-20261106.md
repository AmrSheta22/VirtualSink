# Fresh end-to-end token-max candidate pair routing

The completed ranking probe found that token-max keys substantially improve
initial fact anchors, while direct top2 still rarely contains both facts.
This experiment tests whether reranking a top16 candidate pool into exactly
two attention blocks improves actual answers.

The checkpoint remains the same wider-SWA-trained Qwen2.5-0.5B seed1729 with
the original four frozen KV slots. No training, learned router or gate bias
is introduced. Every policy uses local128 plus two remote32-token blocks per
shared KV group. Layers0-15 use the identical original mean-key semantic top2.
Late routing is active in16-23 and applies to every query block.

Eight policies each score all96 examples:

1. semantic_mean_all: original mean-key semantic top2 throughout.
2. ppr_late: original local+dyadic PPR K8 in late layers.
3. max_raw_late: direct raw token-max top2 in late layers.
4. max_cosine_late: direct cosine token-max top2 in late layers.
5. pair_raw_late: raw token-max top16 followed by pair reranking.
6. pair_cosine_late: cosine token-max top16 followed by pair reranking.
7. candidate_oracle_raw_late: raw direct routing on other blocks; on the scored
   block, select both known facts if present in its live raw top16, otherwise
   select available facts and fill from the same pool.
8. oracle_raw_late: raw direct routing on other blocks; on the scored block,
   supply both fact locations even if absent from its candidates.

For the autonomous reranker, let a,b denote two distinct candidate block IDs
with a>b. Its relevance term is z(s_a)+z(s_b), where s is the query's token-max
score and z is population standardization over valid candidates. Its link term
is z(max_{token u in b} cosine(mean_Q_a,K_u)), standardized over all valid
backward candidate pairs. The final pair score sums relevance and link with
fixed coefficient1. Standard-deviation floors are1e-6. The newer candidate's
mean projected-query vector uses the original GQA grouping. All projected
features are unrotated, matching the existing router's feature space.

Both candidates are wholly before the current local window; link direction
is strictly backward. Scalar token scores are padded with negative infinity.
Early rows with fewer than two eligible candidates preserve valid direct
slots and -1 padding. Candidate scoring runs in bounded query batches4 with
16 candidates. Autonomous functions receive only model tensors and config;
fact positions enter scoring diagnostics and the two explicit oracle controls.

Twelve new generated backgrounds use fixed seed triples11001-11003,
12001-12003,13001-13003,14001-14003. The pinned original generator retains
the aligned two-fact 8K/6K condition (8193 tokens), with eight source-token
counterfactual colors per background. Template hashes and seeds must be
disjoint from both earlier context sets. This preserves eight neutral and
four interfering backgrounds. All twelve remain included regardless of
oracle performance. These are one task template and one frozen model, not
independent training seeds or a broad language-model quality benchmark.

Preparation freezes the data before model evaluation. Read-only feature hooks
must exactly reproduce saved semantic and PPR-late logits, target NLL and
routes on a prespecified old example. The two pair policies then receive a
finite-output CUDA preflight on that same old example; outcomes are not used
to fit coefficients or select fresh contexts. All four preflights use common
weights and frozen KV, verified unchanged. CPU/CUDA tests protect causal masks,
candidate membership, distinct budgets, backward-link direction, invalid-row
statistics, padding, metadata independence and fresh counterfactual isolation.

The main comparison is pair_raw_late versus max_raw_late. Secondary contrasts
include the corresponding cosine pair and direct token-max versus mean-key
routing. Report eight-choice and full-vocabulary greedy accuracy, token and
conditional-choice NLL, late both-fact per-group access, live candidate coverage,
all twelve backgrounds and both background types. Bootstrap intervals resample
paired backgrounds with all eight labels retained (10000 draws, seed20261106).
Contrasts are exploratory and no familywise significance claim is made.

Candidate-oracle and unrestricted-oracle results distinguish candidate recall
from downstream fact use. Candidate pools evolve with each live trajectory;
their coverage is not an outcome-independent oracle upper bound on accuracy.
Exact early-layer route matching, all96 cases per policy, source/data/score
hashes, shared model/prefix hashes and oracle budgets are required. Original
experiments remain read-only. Full historical KV stays resident and token-max
scans token keys; no production throughput or bounded-memory claim follows.

Run `python hpc/deploy_tokenmax_pair.py --submit` on MOHESR A100 MIG.
Artifacts: `artifacts/tokenmax-pair-20261106-r1`.
