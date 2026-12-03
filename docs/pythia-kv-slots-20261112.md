# Pythia-410M mixture slot-count experiment — 12 November 2026

Test 1, 4 and 8 full-valued raw KV slots, joint training, seeds 1729/1730.
Four slots at the new budget is a matched bridge to the previous study.
Budget is 8,388,608 real input positions (4,096 blocks; 2,048 optimizer updates),
the geometric midpoint of 4,194,304 and 16,777,216. Each seed consumes exactly
the first 4,096 semantic blocks of the archived large-mixture order:
1,366 books, 1,365 C4 web and 1,365 arXiv blocks. No repeated domain/block pair.
Only physical buffer order changes to accommodate the inherited permutation.

Frozen FP32 Pythia-410M backbone, archived attention/decoder and repaired AdamW
loop. Sequence 2,048, accumulation 2, token-mean next-token CE, no auxiliary
loss, K LR 1e-4 / V LR 1e-3, decay 0, foreach false, global gradient clip 1,
100-update warmup, cosine to zero at update 2,048. Neither CE nor LR is scaled
by slot count: standard attention uses head-dimension scaling and one joint
softmax; adding slots changes its normalization naturally. Record per-group
L2 and relative updates and clipping rather than normalizing these effects away.
Trainable parameters are 49,152 / 196,608 / 393,216; equal tokens and settings,
not equal parameter or compute budgets. Fixed final endpoints, no best selection.

Initialize from the same training-only anchor: slot1 slices the original first
slot, slot4 reuses the exact archived initializer file, slot8 uses the original
official parallel raw-QKV capture procedure on the first eight anchor tokens.
Archive token IDs and first-four tensor differences for slot8 versus the old
initializer. This compares slot count with its natural anchor-length change;
it does not isolate initialization from capacity. No random new slots or zero
values. All slots occupy fixed RoPE positions 0..S-1; cache-relative real/query
positions. Saved total capacity is 1,024 including S virtual + (1,024-S) recent;
transient attention has 1,025 entries. More slots displace recent context.

Evaluate the exact parent 12 development / 36 confirmation documents and target
IDs with reset caches, same lengths (books 16,384, web/science 2,040).
These are deliberately reused documents, some with observed prior outcomes:
this is exploratory paired follow-up, not fresh confirmatory evidence.
Policies: natural first-four StreamingLLM, frozen1/4/8 and six trained endpoints.
Natural remains first-four for direct old-baseline relevance; frozen controls
match each new initializer. Every policy uses the same total cache budget.
All outcomes retained; immutable development review before confirmation,
with no hyperparameter, endpoint, data or slot-count selection.

Primary contrasts: trained1-minus-trained4 and trained8-minus-trained4 on
equal-weight web/science all-region CE. Report each domain, each seed, per-doc
CE/PPL, versus natural and slot-matched frozen. Historical small/large comparisons
are secondary and change training schedule/budget. Keep old absolute regions
pre 0:1020, transition 1020:1024, post 1024 onward and >10240 for books; also
report slot-specific transition [1024-S:1024] and common pre 0:1016, so the old
pre region is not mislabeled eviction-free for eight slots. PPL is exp(mean CE).
Paired whole-document/two-seed bootstrap, 20,000 draws, 95/97.5% intervals;
never independent tokens. Useful effect 0.5% lower PPL, 97.5% interval below
zero and both seed directions, with 0.5% book-degradation guardrail. Two seeds
limit seed-population inference. No serving-cost or retrieval claims.

Before each slot-count admission and each final checkpoint: independent official
HF raw-key cached oracle through eviction (1,153 positions), finite/full logits,
atol .003 / rtol .0001 blocking; no relaxed thresholds. Mixed parallel/streaming
.01 logit / .001 relative L2 / .001 target CE diagnostic flags stay visible.
Discarded full-length two-microbatch update checks finite K/V gradients, actual
K/V changes, and unchanged backbone. Four-slot initializer byte identity and
slot-aware streaming/parallel CPU regressions run in pinned cluster environment.

New immutable release only; parent and unrelated work untouched. CPU prepare
2h; three one-GPU gate jobs <=2h each; three paired training allocations <=16h
each (96 allocated GPUh), two independent one-GPU workers/node. Dev <=24 GPUh,
test <=72 GPUh, at most two paired evaluation nodes/phase; accounting includes
reserved idle GPUs. Gate6 + train96 + dev24 + test72 =198 GPUh hard maximum,
plus bounded CPU review/report. Space guard 2 GiB. Checkpoint every64 updates,
optimizer/scheduler/RNG preserved; execution recovery requires a new release
and deducting prior allocation time. Nonfinite scientific outcomes remain
diverged; no reseeding/rate rescue or numerical retry-until-pass. Independently
reconstruct raw arrays, identities and contrasts before final interpretation.
No recurring scheduler is created.
