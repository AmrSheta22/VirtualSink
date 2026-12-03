# Preserve-rank1 token-max ablation

The previous pair reranker reduced accuracy and discarded candidate rank1 in
roughly one quarter of late-layer decisions. This experiment tests the causal
effect of a single selection constraint: retain rank1 and select only its
partner. It does not assume that preserving rank1 improves answers.

The pair objective, coefficient1, backward-link rule, standard-deviation
floor1e-6, query/key features, top16 candidate generator, and normalization
populations remain exactly as in tokenmax-pair-20261106-r1. Query relevance is
standardized over every valid candidate, and link similarity over every valid
backward pair. Only the final argmax is restricted to pairs containing candidate
index0. Standardization is not recomputed on the restricted subset. The chosen
anchor may be older or newer than its partner; their content-link direction
always runs from the newer block to the older block.

The new controller executes the byte-pinned parent implementation in a private
module namespace and replaces only rank_pair there. Controls call the original
parent implementation unchanged. No original module, source file, checkpoint
or environment is mutated. Audit checks enforce rank1 retention.

Six policies each evaluate all96 cases (576 forwards): constrained raw,
direct raw top2, unrestricted raw pair, constrained cosine, direct cosine top2,
and unrestricted cosine pair. Raw constrained-minus-unrestricted is primary;
comparison against direct top2 is a guardrail. Cosine contrasts are secondary.
All use the same wider-SWA-trained seed1729 checkpoint, four frozen KV slots,
128 local real tokens and two remote32-token blocks per shared KV group.
Attention gate biases stay zero. Layers0-15 retain common semantic routes;
layers16-23 apply each policy to every query block. Candidate pools at layer16
must match within each raw/cosine comparison. Later pools follow each policy's
live hidden states; rank1 retention refers to that policy's current candidates.

Twelve new generated backgrounds use fixed seed triples21001-21003,
22001-22003,23001-23003,24001-24003. The pinned original task generator retains
the aligned two-fact 8K/6K condition (8193 tokens), with eight source-token color
counterfactuals per background. Seeds and template hashes must be disjoint from
the original30, late-complement12, and unrestricted-pair12 contexts. The data
contains eight neutral and four interfering backgrounds. Every case remains
included. This is a narrow same-template diagnostic with one frozen model,
not independent model-training seeds or a broad quality benchmark.

Preparation freezes the new data before any model scoring. The four existing
direct/unrestricted controls must reproduce saved old-case candidate logits,
target NLL, selected routes and candidate lists exactly. Both new constrained
policies then run finite-output full-model CUDA preflights on the same old
example. Preflight outcomes are not used to tune the score or select fresh
contexts. CPU/CUDA tests cover the shared objective, unchanged optimum when
feasible, padding, causal budgets, identical candidate generation, mandatory
rank1 retention, private-module isolation, absence of metadata dependence and
fresh counterfactual isolation. Model/prefix bytes must remain unchanged.

Report eight-choice accuracy, full-vocabulary greedy accuracy, target and
conditional-choice NLL, both-fact access, candidate coverage, rank1 retention,
and lost rank1 facts. Include each background and background type. Paired
bootstrap intervals resample whole backgrounds with all eight labels retained
(10000 draws, seed20261106); multiple contrasts are exploratory. No claim of
familywise significance, serving throughput, or bounded historical KV memory.

Run `python hpc/deploy_anchored_tokenmax.py --submit` on MOHESR A100 MIG.
Artifacts: `artifacts/anchored-tokenmax-20261106-r1`.
