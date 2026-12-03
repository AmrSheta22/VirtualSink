# Paired two-fact routing diagnosis

This follow-up diagnoses the completed long-distance screen. It reuses its
hardest aligned 8K / roughly 6K two-fact cases: three backgrounds (data seeds
1729, 2718, 3141), each paired with eight counterfactual colors. These are reused
diagnostic examples, not a new generalization benchmark or independent training
seeds. The single-fact task remains unqualified and is excluded by task design.

The saved final-query route traces are analyzed per layer and shared KV group
for relation-fact access, value-fact access, both in one group, both across
groups, and access anywhere across layers. Layer order is descriptive, not
proof of information flow. No attention-weight attribution claim is made.

The GPU intervention uses semantic and dyadic-PPR-K8 as separate bases, each
with seven arms: exact baseline replay; relation-only in all layers; value-only
in all layers; both facts in early (0-7), middle (8-15), late (16-23), or all
layers. This is 14 cells x 24 examples = 336 forwards. All eight colors and all
three backgrounds run in every cell, without selecting on correctness.

Only the final query block's two remote slots are replaced in active layers,
in every shared KV group. Other blocks retain that arm's live base routing.
Single-role swaps prioritize the specified evidence block, then retain the
first distinct baseline tile; nearest eligible remote filler is a deterministic
fallback. Both-role swaps use exactly the two known evidence blocks. Locations
never depend on the color label. The local window, frozen four-slot KV prefix,
weights, source runtime, context and zero gate biases remain identical. Later
base routes may change in response to earlier interventions; that is part of
the causal effect. No optimizer or backward pass is used.

The common parent checkpoint, original source, dataset, score files and model
parameter/prefix bytes are hashed. Each baseline replay must reproduce all
parent candidate logits, loss and selected routes exactly before it qualifies.
The intervention matrix depends on both successful baseline jobs. All arms,
including failures, are retained. No source changes are made to the parent.

Endpoints are paired answer accuracy, target NLL and correct-vs-best-incorrect
candidate-logit margin changes, per background and pooled descriptively. The
original local-only-nonquery oracle's 75% accuracy is a contextual reference;
the new both-all swap retains each base's other routes and is a different
intervention. Full historical KV remains resident. No serving-speed or bounded
memory claim follows. A swap benefit supports a missing-access explanation;
failure even with both facts calls for examining attention use and backbone
competence rather than treating selected-block recall as sufficient.

Run `python hpc/deploy_ppr_fact_diagnostic.py --submit` on MOHESR A100 MIG.
Artifacts: `artifacts/ppr-fact-diagnostic-20261105-r1`.
