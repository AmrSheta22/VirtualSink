# Bug audit prompted by apparent inconsistency

User3November explicitly asks to check code for bugs under an assumed deterministic environment. This extends the verification task with a bounded diagnostic, not another performance sweep. Existing93-case audit complete;12-case no-I/O timing219653 remains isolated. New root `/cluster/users/alex116u1/data/pythia-sink-bug-diagnosis-20261103`, jobs.tsv diagnosis219659 afterany219653 on responsivecomp003. Never overlap it with timing work. Bibalex HPC skill/hpc/bibalex_remote.py. Existing scientific decoder sources copied UNCHANGED; diagnostic adds chronology controls and explicit reproducibility settings.40min limit, rough15–25min expected; refine measured progress.

## Confirmed issues versus hypotheses

1. Previous duplicate static labels were the SAME backend. That was a comparison-design/reporting error, corrected by the genuine separate-bank run. It was not independent evidence of equal implementations.
2. Old throughput measured progress writes/prints inside timed regions; some intervals were unexplained outliers. No-I/O follow-up addresses that confound. No proven NFS/thermal diagnosis is asserted.
3. New actual harness reporting bug reproduced by a regression test: hpc/verify_sink_timing.py report returned normally with all_original_ce_gates_passed=false. Fixed LOCALLY for future releases: save FAILED_ORIGINAL_CE and exit2. Same required-gate failure behavior fixed in hpc/verify_distinct_sinks.py for original CE/historical reproduction. Existing running frozen jobs were not edited; historical required gates were TRUE, so this was not the cause of their reported numeric results. Additional strict full-logit diagnostic flags remain explicitly separate from required original gates. Test failed before patch, passed after.
4. No ring-index or unwritten-read bug reproduced so far. Eight new CPU tests NaN-poison all unwritten recent slots, hook every layer's actual projected raw KV into an independent chronological history, and compare ALL stored keys/values through3ringwraps at capacities8/17 and prefix lengths4/1 across packed-native,packed-split,separate and chronological-control decoders. Outputs stay finite and raw contents match bitwise. Existing14tests passed previously.
5. All THREE loss-array hashes are identical WITHIN EACH of the five historical implementations. Thus repeated same-configuration target-loss outputs are bitwise reproducible; variation between capacities/layouts/attention operation order is not evidence of run-to-run output nondeterminism. That does not prove deterministic timing, allocator traces across different layouts, or all-vocabulary repeat identity.

Earlier jobs did not explicitly enable deterministic algorithms or cuBLAS workspace controls, and the shared HPC/GPU clocks/I/O environment was not established as deterministic. Fixed inputs are insufficient to claim that the entire environment is deterministic.

## GPU diagnostic controls

New hpc/diagnose_sink_determinism.py enables torch.use_deterministic_algorithms(True), cudnn deterministic, benchmarkFalse, TF32False, fixed Torch/NumPyseed1729, CUBLAS_WORKSPACE_CONFIG=:4096:8 BEFORE CUDA startup. No model/data/precision/threshold changes. Source and original asset hashes checked. Same Pythia410M FP32/same firstfour testprefix/capacity1024,2059 following predictions through more than two recent-ring wraps. Independent officialHF raw-key oracle seeded exact sequential captured KV.

Compare EIGHT decoder streams in one diagnostic process:

- Circular packed native, normal and NaN-poisoned unused storage.
- Circular separate virtual split attention, normal and NaN-poisoned.
- Chronological gathered native attention, normal and poisoned.
- Chronological gathered split attention, normal and poisoned.

Chronological controls use the same circular storage but gather real entries in oldest-to-current order BEFORE attention. These gathers/cats are VALIDATION ONLY, not claimed optimized or timed for performance. They isolate storage/reduction permutation from KV retention/RoPE/eviction semantics. Native versus split chronological then isolates GEMM/reduction grouping. Do not assume a numerical explanation before results.

All normal/poisoned full vocabulary vectors must remain finite and are compared bitwise perstep; whole-logit-stream SHA256 also saved for each. Record maximum logit/relativeL2/targetCE error versus officialoracle, strict violation count, FIRST violating prediction, before/afterwrap error, and prefix evidence. SAME strict logit atol.003/rtol.0001 and originaltargetCE.003 thresholds; no relaxation. Direct baddbmm(beta=0) test checks NaN-initialized output is ignored. At selected wrap steps/layers, compare same-FP32-input native/split attention outputs against FP64 attention arithmetic, documenting that this is not a full FP64 model. No claim that deterministic algorithms make different FP32 reduction orders bitwise equal.

Outputs rootprogress.json/complete.json and logs; numerical flags are evidence, not hidden under jobCOMPLETED. New strict chronological controls may reveal reference/setup issues or reduction-order effects; investigate actual results, do not label a fail harmless by assumption. Known mainaudit strict flags remain preserved.

## Continuation

Existing recovery monitor must now follow main93 complete, timing219653 and additional diagnosis219659. User explicitly requests continued recovery on execution failures; preserve evidence and verified finished cases, fixes in NEW frozen releases, never alter running source/environments/gates or touch unrelated oldcancelled campaigns. Routine healthy notifications~3h, meaningful bugs/recovery/completion promptly. Final combined report must distinguish actual code/reporting defects, reproducibility, layout/config dependence, numerical precision limitations and corrected clean timing. Stop monitor only after these bounded phases verified, or explicit user cancellation; no endless newbenchmark expansion.


## Checkpoint and completed clean timing

NoIOtiming12cases independently verified, including losses/SHA/token/prefix/pointers/snapshot/currentcounters/blockmapping/wall-event arithmetic. Medians packednative27.245,packedsplit23.483,separate23.682,arena23.657tok/s; ranges savedin timing/independent-verification.json; allsame-method repeats exactlosses. OldIOoutliers notusedfornewrates.

DeterministicGPU219659 at10:03:33 Cairo:512/2059predictions,all4normal/poison pairsbitwiseequal,chronologicalnative exactHFlogit/CE0;chronologicalsplit firststrictviolation atprediction173 BEFOREeviction, maxlogit.00320458/targetCE.00030184. No fullrun conclusion yet; fullhistory/FP64checks completeatend. Monitorupdated to completedtiming+remainingdiagnostic.


## Final verified outcome

219659 completed10:14:58 in15m56. All2059normal/poison full-vocabulary pairsbitwiseequal/hashesmatch. Chronologicalnative exactHF0logit/CE throughout; ringnative onlydiffersafterwrap,maxlogit.006737; chronologicalsplit andringseparate firststrictviolation173 BEFOREeviction. Split/native same-inputFP64attention samples show~3e-8–1.2e-7 directoutputdifferences, notfullFP64model. AlloriginalCE gatespass(max.001249 includingnewchronologicalsplit); stricterfull-logitflagremainsfailed forreordered/split paths. Requiredreportingfailurebugfixed/tested locally; no cacheindex/uninitializedread bugreproduced. Clean12timing and93maincases independentlyverified. Local artifacts/pythia-distinct-verification-20261102/FINAL-AUDIT.md andbug/FINAL-BUG-AUDIT.md containfullcorrectedfindings. Monitor stoppedafterverifiedcompletion.
