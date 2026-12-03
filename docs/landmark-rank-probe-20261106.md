# Read-only mean-landmark versus token-maximum ranking probe

This diagnostic tests whether mean block keys dilute relevant token matches or
whether raw key norms dominate the initial anchor. It replays all twelve
backgrounds and eight counterfactual colors from the completed late-complement
experiment: 96 identical 8193-token forwards, one frozen checkpoint, exact four
frozen KV slots. These are reused diagnostic backgrounds, not a new held-out
accuracy benchmark. No training or outcome-dependent case selection occurs.

The model uses its original semantic top-2 routing throughout all24 layers.
A read-only k_proj hook captures raw, unrotated token keys in the same shared
KV groups as the original router. At the scored query block, each layer and
group evaluates four scores using the identical original grouped query:

1. mean_raw: q dot mean(K_block) /sqrt(D), the original semantic score.
2. max_raw: max over actual tokens of q dot K_token /sqrt(D).
3. mean_cosine: cosine(q, mean(K_block)).
4. max_cosine: max over actual tokens of cosine(q, K_token).

These are maxima of scalar token scores, not coordinatewise maximum key
vectors. Cosine controls separate normalization effects from pooling effects.
Both token methods pad scalar scores with negative infinity. Every method
restricts candidates to exactly the original completed remote blocks, with
no future or in-window reads. For this query, there are252 eligible blocks.
The score functions receive no fact locations. Metadata is consulted only
after scores are formed, to report evidence ranks and coverage.

All96 instrumented forwards must reproduce the saved semantic candidate
logits, target NLL and selected routes exactly. The raw mean score's top2 must
also reproduce the active semantic router at every scored layer/group.
Maximum-token and cosine rankings never alter attention in this diagnostic.
Model, prefix, parent evidence, dataset and source identities are hashed.

Outputs include all-layer and late-layer (16-23) evidence ranks for relation
and value facts, optimistic/pessimistic rank intervals for ties, reciprocal
ranks, first-anchor fact hit rate, fact recall and joint coverage at1/2/4/8/16.
Descending-score order uses lower block ID to break ties for diagnostic
cutoffs; original topk equivalence is checked separately. Report each layer
and background. Layer/head/label observations share twelve backgrounds and
must not be presented as independent experimental replicates.

The probe also records top1 mean-key norm percentile and whether the winning
token in an evidence block lies inside its fact span. These are descriptive
diagnostics of ranking behavior. Scores use unrotated features to isolate the
same landmark representation used by the existing router. No end-to-end answer
accuracy or serving-efficiency claim follows for alternative scorers.

Run `python hpc/deploy_landmark_rank_probe.py --submit` on MOHESR A100 MIG.
Artifacts: `artifacts/landmark-rank-probe-20261106-r1`.
