# Fresh-background test of late complementary routing

The completed oracle-substitution diagnostic motivated direct retrieval of both
facts in later layers. This experiment freezes the existing wider-SWA-trained
Qwen2.5-0.5B checkpoint and exact four frozen KV slots. It performs no training.

Twelve fresh generated backgrounds use seeds 4101-4103, 5201-5203, 6301-6303,
7401-7403. Generation uses the byte-pinned original task generator in four
prespecified triples, retaining only its aligned two-fact 8K/6K condition.
There are 8193 input tokens and eight counterfactual colors per background,
changing exactly one distant source token. Template hashes and seeds must be
disjoint from all original generated examples. These backgrounds use the same
task template; they are not independent model-training seeds. The generator
produces eight neutral backgrounds and four with unrelated-item color records.
Every background remains included regardless of policy or oracle performance.

Eight policies each score all 96 examples, totaling 768 model forwards:

1. SWA192 throughout.
2. Semantic top-2 throughout, also the common late-stage reference.
3. Original local+dyadic PPR K8 throughout.
4. Semantic through layer15, PPR K8 in16-23.
5. Semantic through15, diversity selection in16-23.
6. Semantic through15, bridge search in16-23.
7. Semantic through15, complementary bridge+diversity selection in16-23.
8. Semantic throughout, with both known fact locations supplied only to the
   scored query block in16-23 as the oracle reference.

All policies except SWA retain a 128-token local window and at most two 32-token
remote blocks per shared KV group. Attention gate biases remain zero. Every
autonomous late policy operates on every query block; it never receives fact
locations, color IDs, text parsing, or scorer metadata. Layers0-15 must reproduce
the semantic reference's routes exactly in all matched late-policy examples.

The first retrieved tile remains the original semantic top-1. A read-only q_proj
hook produces completed-block means of projected queries, using the original
GQA head grouping. For query i and its first tile a, the second-tile score is
z(q_i dot k_j) + z(mean_Q_a dot k_j) - 0.5*cos(k_a,k_j). Population z-scores use
only eligible historical candidates for the current query. A variance floor
of1e-6 protects constant rows. Bridge-only removes the cosine term; diversity-only
removes the bridge term. No coefficients are fit or selected using fresh outcomes.
Both stages may select only blocks wholly preceding the current local window;
the second slot must differ from the first. Current-query eligibility governs
both content searches. The PPR comparators retain their original directed graph.

The q_proj hook reads features without replacing model arithmetic. Before policy
jobs start, instrumented semantic and PPR forwards must exactly reproduce an
original scored 8K case's candidate logits, target loss and routes. Unit tests
check horizon masking, distinct causal budgets, semantic first-anchor identity,
partial-block query pooling, synthetic complementary retrieval, absence of
metadata dependence and fresh counterfactual isolation. Dataset, source,
checkpoint, model and frozen-prefix identities are pinned and verified.

Primary comparison: complementary late routing versus semantic throughout,
paired across all twelve backgrounds. Endpoints include eight-choice accuracy,
full-vocabulary greedy accuracy, target NLL, conditional choice NLL and late-layer
joint per-KV-group evidence coverage. Secondary contrasts isolate PPR, bridge and
diversity. Report each background and background type, plus a descriptive 95%
paired-background bootstrap interval with all eight labels kept together
(10000 draws, seed20261106). Multiple contrasts are exploratory; no familywise
significance claim is made. Oracle capability is reported for all fresh contexts
without post-outcome filtering. Exact SWA counterfactual independence beyond its
whole-model receptive field remains a correctness check.

The frozen full historical token KV remains resident. Candidate scoring scans
block landmarks in bounded query batches. Instrumented timing includes recording
and synchronization; this experiment establishes no serving-speed or memory
advantage. All original releases and scored evidence remain read-only.

Run `python hpc/deploy_late_complement.py --submit` on MOHESR A100 MIG.
Artifacts: `artifacts/late-complement-20261106-r1`.
