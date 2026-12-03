# Sequential-prefix capture repair — 25 October 2026

The user authorized fixing the diagnosed FP32 prefix-capture mismatch and reporting corrected results. This release uses raw KV captured from the same sequential NeoXDecoder as the physical-prefix control. It preserves the strict .003 maximum per-token CE equivalence gate. Original r4 sources, checkpoints, losses and failed report remain unchanged.

Remote root: `/cluster/users/alex116u1/data/pythia-prefix-kv-20261025-sequential`. Local artifacts: `artifacts/pythia-prefix-kv-20261025-sequential`. Authoritative jobs.tsv: validation218081, training218082, evaluation array218083 indices3–5/concurrency3, CPU report218084. No automatic requeue. Bad-node exclusions comp004/005/013/014/015/016. Gate pinned to healthy comp003. Use Bibalex HPC skill and hpc/bibalex_remote.py.

## Scope

Pythia410M FP32 backbone frozen; four raw KV slots/head/layer,196608 trainable parameters, full nonzero values, fixed virtual RoPE positions0–3 and joint attention. Cache1024 saved total/four memory+1020 recent, transient1025. First four PG19 TRAINING tokens determine initialization. Same seed1729,256steps,1048576input tokens,2048-token eviction-aware blocks/accum2,LR1e-4/warmup25/cosine/noaux. Repeat training from corrected initialization so new frozen/trained comparisons share that initialization; old trained weights are not relabeled or reused.

Unchanged FIFO/natural-real-prefix/fixed-training-physical-prefix outputs are reused via read-only symlinks to r4. The baseline decoder source is verified unchanged (allowing newline normalization). reused-results.json pins each original folder, complete/identity/loss-array SHA256 and original identity. The report verifies these, model/data/anchor/cache/precision compatibility, common prediction/book boundaries, all finite400k arrays and CE aggregation. New frozen/trained/zero_value identities refer to the new root and final checkpoint. Sources are frozen with source-sha256.json.

## Gates and reporting

Four regression tests, including sequential capture raw-cache equality and virtual-versus-physical predictions through tiny-model eviction. Real-model preparation compares production physical and virtual decoders over1153 training predictions including eviction; records max logit/target CE differences. Independent cached HF oracle and separate mixed-operation parallel gates remain unchanged pre/post-training. A report equivalence failure writes FAILED_VALIDATION.json with numeric measurements before raising, preserving the .003 criterion.

Streaming array3=frozen corrected capture;4=trained corrected initialization;5=trained keys/zeroed values. Each scores identical400000 PG19 targets, separate-book targets/persistent cache/no cross-book scored target, all FP32/cache-relative positions. CPU report checks all six policy outputs; first three are explicitly reused. complete.json gives post-eviction1024 onward, beyond10240, last65536 CE/PPL and virtual attention. Report trained versus newly initialized frozen, natural StreamingLLM and zero-value ablation separately; compare original r4 results as historical. One seed/reused corpus do not establish significance or generalization.

## Initial confirmation

Validation218081 started on comp003 at00:46:00 Cairo25October. Four tests passed in3.96seconds. Full model gates still running at this observation; no corrected full-stream scores or new training outcomes are available yet. Old400k post-eviction PPLs are reference results only: FIFO105.38888,natural17.80989,fixed17.78475,old-frozen17.784752,old-trained17.71237,old-zero26.94612.

Estimated times from the prior measured run: roughly55minutes training including final checks, about6.5hours per virtual streaming policy, plus validation and queue delays. Three evaluations may overlap depending on GPU allocation; do not claim a precise completion timestamp before allocations and throughput are observed. Three-hour monitor should collect the final corrected report automatically.

## Attempt outcome and narrowed control repair

Validation218081 failed the separate mixed-operation parallel CE gate: maxlogit0.00848317,relativeL2 .0002128448,max target CE .0014228821 > .001. Neither new training218082 nor evaluations218083 ran. No tolerance was relaxed. Report218084 consequently failed for missing outputs. Preserve this attempt unchanged. The corrected capture function and four regression tests passed, and its physical-control gate passed; the failure blocks claims about new sequential-initialization training.

Current authorized work completes the original report repair without inventing a new trained result: see docs/pythia-prefix-kv-control-repair-20261025.md and remote pythia-prefix-kv-20261025-control-repair, jobs218085–218087. It retains original validated training and original matched frozen baseline, while independently rerunning the corrected frozen control for physical/virtual equivalence.
