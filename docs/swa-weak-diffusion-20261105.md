# Weak, layer-selective frozen-KV diffusion — 5 November 2026

The user authorized the proposed diagnostic and four-arm comparison with “Go for
it.” Earlier warm-start trials kept final two-hop weight0.9 and did not improve
final quality. This experiment fixes effective two-hop weight0.1 permanently,
without a warm-up to stronger diffusion. Frozen nonzero KV is used in all arms.

## Frozen scientific plan

Twelve trials: methods frozen_swa, frozen_wide_swa, weak_all, weak_every4 x seeds
1729/2718/3141. Qwen2.5-0.5B pinned revision060db6499f32faf8b98477b0a26969ef7d8b9987;
all attention projections train in ALL layers for every arm. No FFN training,
new learnable parameters, or auxiliary loss. Same exact canonical four raw KV
slots from the first four training tokens as the previous experiment; no test
fitting or prefix recapture for scientific trials. Prefix buffers stay immutable.

For conditional physical transport P, gate G and frozen source S, weak layers
compute WO[G*(0.9*P*V+0.1*P**2*V)+S]. Implemented as anchored K2 with alpha0.9,
outer mix1. No independent lambda hyperparameter is tuned. weak_all selects
all24 layers. weak_every4 selects zero-based3,7,11,15,19,23 (one-based4..24 in
steps of4). Other layers use ordinary one-hop SWA. Ordinary total capacity128
contains four prefix slots and124 physical entries including self. Wide control
uses247 physical entries plus four prefix slots (total251), matching K2 support.

IMPORTANT CONTROL REPAIR: the old wide arm changed both physical attention width
and frozen-query RoPE saturation. Here EVERY arm pins virtual keys at0..3 and
virtual-query coordinates to min(position,123)+4, even when physical window247.
Raw virtual scores at identical query inputs must be bitwise invariant to changes
in physical width. Old numerical results remain valid measurements of their
combined policies, but the old wide gain was not an isolated width effect. The
old same-width diffusion-versus-ordinary comparisons are unaffected.

Each trial512 updates,2 microbatches of512 tokens,524288 input tokens. Identical
seeded1024 unique training-block orders (indices2..8193), AdamW LR2e-5 with32-step
warmup/cosine512, weight_decay0.01, grad clip1, noaux. All start from the pinned
pretrained backbone. Same training data/order as the previous512-step experiment
for comparability. Validation16 blocks0..15 at0,32,64,128,256,384,512. Fresh
final-test64 blocks80..143, disjoint from pilot0..15 and warm-start16..79. Test
only fixed final512 weights; no checkpoint selection or outcome-driven tuning.
This remains the same previously inspected WikiText corpus, not a new corpus.

## Diagnostics before optimization

On initial frozen-SWA hidden states for validation blocks0/1, measure per layer
and head the conditional P**2 probability mass outside the original physical
window, one-versus-two-hop value RMS, centered token variance, adjacent-token
cosine similarity, and projected-update changes at eta0.05/0.1/0.25. Dense
512x512 probabilities are used ONLY for this bounded diagnostic, not training.
Measure two-block validation loss with weak eta0.1 in each layer individually,
and with all layers at eta0.05/0.1/0.25. These observations do not select the
training eta;0.1 and layer placements are fixed before all outcomes. Local
geometry changes alone do not prove oversmoothing causes a language-model gap.

## Counterfactual retrieval probe

Freeze tokenized probe.json before GPU training using the model's pinned
tokenizer JSON (hash retained locally). Length512, source distances64/120/160/
240/320 from the final prediction, two fixed background/key templates, eight
single-token color answers. Every group has eight counterfactuals differing at
exactly ONE source token. Ground-truth answer is never appended to the query.
Missing-fact input is identical across truth labels. Near-copy control repeats
the fact within the last124 positions. Candidate-choice accuracy and full-model
correct-token log-probability are stored; source sensitivity is candidate
log-probability gain relative to the missing input. Missing inputs are scored
once per group, not treated as eight independent observations.

Preflight scores80 near-copy controls and10 missing inputs. Final evaluation per
trial scores80 retrieval examples,80 near-copy examples and10 missing inputs.
Near-copy accuracy>=0.75 is required for a capability interpretation; otherwise
report the probe unqualified/descriptive, without blocking the LM comparison or
inventing benchmark-specific training. Distances beyond a single-layer window
are NOT beyond the whole24-layer model receptive field. The probe does not
establish long-context streaming/retrieval ability. Background groups, not eight
labels on one background, are the natural paired units.

## Validation, checkpoints and execution

Tests independently check effective eta weights and gradients, deterministic
layer placement with unchanged parameters, coordinate invariance across widths,
manual-chain remote mass and geometry, counterfactual isolation, and all earlier
diffusion/native/frozen checks. GPU preflight must also pass the strict existing
full-model frozen-decoder gate and produce finite diagnostic records. Retrieval
qualification may fail as a scientific finding; numerical execution failure
blocks training and must be repaired in a new frozen release.

Checkpoints every128 updates store trained attention/optimizer/RNG/history and
full case provenance, including per-layer hop/alpha/mix/coordinate configuration.
Recovery uses a fresh attempt with the exact-provenance checkpoint; no source
editing in a running release. Final prefix buffers are separately saved. Final
retrieval evaluation completes BEFORE complete.json is written; an evaluation
failure can recover from the512-step checkpoint without extra optimization.

Bibalex root /cluster/users/alex116u1/data/swa-weak-diffusion-20261105-r1; local
artifacts/swa-weak-diffusion-20261105-r1. Use Bibalex skill and hpc/bibalex_remote.py.
All12 cases are assigned to Bibalex to avoid mixed runtime/hardware across seed
groups. At planning Bibalex had multiple idle K80 nodes; MOHESR was running an
unrelated other-chat workload, which must not be disturbed. Concurrency at most4;
do not equate the submitted limit with actual allocations. Every batch sources
hpc/hpc_runtime.sh. Inspect logs at least20 seconds after submission and verify
actual application progress, not just RUNNING. No long training on login/local.

At completion independently verify12 identities,6144 optimizer records, effective
weights and placement, source/assets/data-order/actual-token hashes, exact final
KV buffers, finite LM/retrieval records, probe counterfactuals/control qualification,
paired metrics and layer-diagnostic arithmetic. Report same-hardware paired PPL
and retrieval/source-sensitivity versus both ordinary and fixed-coordinate wider
SWA. Timings are descriptive end-to-end updates, not isolated kernel benchmarks.
Preserve all failed attempts and original gates; no easier OOM retries, hidden
budget extensions, or test-driven changes. Final report then stop the monitor.

## Submission and initial observations

Gate233335 completed5November22:17:44 Cairo:74 tests passed,2 optional HF checks
skipped. The original strict full-model frozen decoder gate passed(maxlogit
0.000252724,maxCE0.000030041). Canonical prefix bytes match the prior experiment,
and fixed-coordinate virtual scores are invariant to physical width. Pretrained
baseline near-copy control accuracy was80/80, also independently checked locally
for candidate normalization and counterfactual protocol. This qualifies the probe
instrument initially; each trained model must still pass its own near controls.

Diagnostics saved48 block/layer records. Unweighted initial averages across
heads/layers/two blocks: conditional two-hop mass outside W0.10519; two-hop to
one-hop value RMS ratio0.85659; centered token-variance ratio0.51433. These are
operator diagnostics at baseline inputs, not trained-model causal conclusions.
Some heads have RMS/variance ratios above1. The fixed two-block eta sweep gave
CE changes -0.00351/-0.00279/+0.03682 for0.05/0.1/0.25; the training plan remains
eta0.1 as frozen before outcomes. No tuning or extra training arm was added.

Training array233336 has12 cases, limit4. At22:19:57 indices0..3 were actually
training oncomp006/comp002/comp003, with finite initial validation and optimizer
progress; other8 pending JobArrayTaskLimit. Initial all16-block validation CE:
ordinary2.896013, weak_every4 2.896169, weak_all2.901969 for seed1729. These initial
function changes are not final quality results. About2–3 hours is plausible if
four allocations continue at the measured4.3–4.6s/update, plus validation,
checkpoint and retrieval overhead; queue changes can alter completion time.

Local verifier: `python hpc/verify_weak_diffusion_results.py --collect` during
monitoring, then `--collect --proof` at all12 completion for independent remote
source/model/data/checkpoint/retrieval hashes and actual token reconstruction.
Do not use the older warm-start verifier with different test indices and arm
definitions. It emits a partial record until all scientific cases and proofs
pass, then independent-verification.json, FINAL-RESULTS.md and learning-curve CSV.
Monitoring automation verify-weak-frozen-kv-diffusion-trials follows this root
every15 minutes, stays quiet on unchanged healthy state, recovers failures and
removes itself only after the verified final report. Other-chat workloads stay
untouched; MOHESR is not allocated for this experiment.

## Verified completion — 6 November 2026

All12 cases completed successfully on their first attempt. Training began
5November22:17:56 and the last job ended6November01:10:19 Cairo:2h52m23s
including scheduling gaps. Individual jobs took42–46 minutes. No failed scientific
attempt, workload reduction, extra update or test-driven arm was introduced.

`python hpc/verify_weak_diffusion_results.py --collect --proof` passed all12 cases
and6144 update records, including remote model/data/source/checkpoint hashes,
actual training-token reconstruction, exact final frozen KV tensors, effective
mixtures/layer placement/coordinates, and evaluation arithmetic. All trained
models passed their near-copy controls80/80. Learning curves were generated as
CSV/PNG/PDF and the rendered figure was visually inspected.

Final PPL computed from mean test CE across three seeds: ordinary frozen SWA
14.745; fixed-coordinate wide SWA14.028;10% two-hop in all layers14.760;
10% two-hop every fourth layer14.747. All-layer diffusion has+0.000983 mean
paired CE versus ordinary, every-fourth+0.000143. Weak diffusion largely removes
the previous strong-diffusion quality penalty but provides no measured LM gain;
the every-fourth differences are especially small and are not a broad equivalence
claim. Wide SWA reduces mean CE by0.049872, about4.86% in PPL, versus ordinary.

Retrieval choice accuracy is100% for all arms at distances64/120. At160/240,
wide SWA achieves100% while ordinary and both diffusion arms remain at12.5%
(eight-choice chance). At320 all arms are at12.5%. Weak all-layer diffusion
increases mean source sensitivity at160 from0.0025 to0.0156 candidate log-prob
units without changing accuracy. This is a small signal, not successful recall.
These observations cover two fixed backgrounds per distance in reset512-token
blocks, not streaming or general long-context retrieval. All results use the same
previously inspected corpus with fresh final blocks; three training-order seeds
do not establish broad statistical significance or convergence.

Final artifacts: `artifacts/swa-weak-diffusion-20261105-r1/FINAL-RESULTS.md`,
`independent-verification.json`, `validation-curves.csv/png/pdf`, and compact
per-case evidence under `evidence/bibalex`. The completed experiment's monitoring
automation is removed after verification; no further trials are scheduled here.
