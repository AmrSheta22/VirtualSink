# Distinct preallocated retained-prefix versus separate virtual KV

User explicitly authorized the corrected comparison after identifying that the earlier two static labels ran one shared decoder. That older shared-backend result does NOT independently compare separate storage implementations. New remote `/cluster/users/alex116u1/data/pythia-distinct-sinks-20261102`; local artifacts same name. Authoritative jobs.tsv, Bibalex HPC skill and hpc/bibalex_remote.py. New frozen release; all previous releases/evidence untouched. Native allocator/max_split_size_mb64, original pretrained Pythia410M FP32/no training, same first3077 PG19 IDs and3072 scored targets following first-four token capture. Four prefix slots/RoPE0–3,1020 saved recent/1021 transient recent,1024 logical saved/1025 transient total,192MiB logical full cache. Identical scientific assets, targetCE gate.003, no tolerance relaxation.

## Actual implementation distinction

The packed retained-prefix decoder holds each layer's raw K and V in two preallocated [1,16,1025,64] tensors. Protected first-four and the recent-token ring are views of the SAME storage. It uses the original fused joint attention path.

The separate virtual decoder allocates four distinct tensors per layer: independent immutable K/V banks [1,16,4,64] and independent recent-only K/V rings [1,16,1021,64]. Storage nonaliasing, exact tensor shapes,96 distinct cache storages versus48 packed, constant pointers and unchanged prefix values/keys are asserted. Virtual banks are cloned once from exactly the same first-four TEST-token sequential captured raw KV as the packed method. No training-prefix/content confound. Allmodel parameters and virtual tensors remain frozen.

Separate attention rotates virtual keys at0–3 and recent raw keys at their chronological cache-relative positions, applies SAME1/sqrt64 scaling, concatenates only the two score arrays, and uses ONE joint softmax. It splits the resulting probabilities, computes weighted virtual values plus weighted recent values. No raw-K or raw-V concatenation, no second softmax. After wrap, storage order is circular and RoPE remapping preserves chronology; the current query has identical relative position. Per-token targetCE must remain within.003 of original physical decoder; FP32 operation-order differences are measured, not hidden.

An extra packed-split-math control uses packed storage but exactly the same split score/softmax/value-reduction routine as the separate virtual decoder. The primary systems comparison is packed-native versus separate virtual; it changes layout AND attention operations. Packed-split versus separate isolates layout more closely. Both comparisons are reported separately, so kernel overhead is not misattributed to virtual storage.

## Cases and checks

Fifteen fresh-process full-model cases, three repetitions each in rotated order:

1. Original dynamic retained-prefix.
2. Original dynamic virtual KV.
3. Preallocated packed retained-prefix/native attention (static_physical).
4. Preallocated genuinely separate virtual KV/split attention (static_virtual).
5. Packed storage/split attention control (packed_split).

All dynamic baselines are rerun in the new allocation. CPU tiny-model tests passed for packed reference, distinct separate banks and matched-math control through repeated wraparounds, immutable prefix, constant addresses, saved-capacity limits and nonaliasing. Local newer Transformers gets an explicit legacy-interface test adapter; GPU runs unchanged pinned legacy model/runtime. Full-model numerical checks are required: every new case compared immediately to dynamic physical repeat0, and all cases at final report to corresponding repeated physical case. A failed gate preserves outputs and triggers diagnosis/recovery, never relaxed thresholds.

Measurements use identical initial GC/empty_cache only before decoding; include all persistent cache banks in totals, no emptying during measurement. Samples through growth/eviction/wrap; final1024 of3072 predictions are steady timing after2048. Save current/peak allocated,reserved,inactive-split, allocation/free/segment counts, retries/OOMs, final snapshots/holes, logical/backing memory, source/token identity, storage layout proof. Compare peaks AND ending fragmentation, report all repetitions/ranges and medians. Reserved slack is not alone fragmentation. No maximal serving-capacity/new-GPU/paged-engine/generalization claim. Frozen banks still occupy four entries; no inherent rawpayload reduction is assumed.

## Recovery and reporting

Single eligible GPU, no single-node pin, excludes startup-stalled comp012 and previously bad001/004/005/013/014/015/016. Time limit90min; expected roughly40–55min based on prior measurements, refine by throughput; queue ETA unknown. Run source and asset hash checks before any benchmark. Per-case results/inference-{variant}-{repeat}/progress,complete,losses,snapshot. Root latest-parity.json,REPORT.md/statistics.json orFAILED_PARITY.json. Store small results/observations locally, no credentials/giant checkpoints.

The user's instruction 'when a failure is detected, the work must then be continued' persists. Monitor checks15min, recovers failures autonomously in new frozen releases preserving evidence and unchanged scientific gates. Watch actual STARTED/ENV_READY/progress, not Slurm RUNNING alone. Diagnose allocated empty-log/zeroCPU stalls after several minutes and recover responsive-node scheduling; avoid prolonged restrictive pinning. Preserve partial verified cases and resume only missing/invalid ones with matching source/settings identities. Do not touch unrelated jobs/old intentional cancellations. Notify failures/recovery/completion promptly; routine updates~3h. Only delete monitor once ALL15 outputs are VERIFIED and final result reported, or explicit user cancellation. Source/math correctness failure may require revision/revalidation, not a tolerance change.


## Recovery history and current r3

219113 comp008 startup stall was intentionally cancelled after3m02s with empty logs/zero cases. R2 root pythia-distinct-sinks-20261102-r2, job219114, started on comp003 and completed valid physical0/virtual0 (identical3072 target losses), then failed before static decoding: Python UnboundLocalError because loop variable memory shadowed imported memory() stats function. No decoder/parity failure occurred.

Current root /cluster/users/alex116u1/data/pythia-distinct-sinks-20261102-r3, benchmark219115 on comp003. ONLY hpc/benchmark_distinct_sinks.py changed: rename loop variable prefix_bank, add hash/identity-verified reuse of completed cases. Models/decoder implementations/data/precision/gates unchanged. New sourcehash map asserts only harness file changed. Two baseline outputs are pinned/symlinked unchanged from r2 via reused-cases.json;13 cases remain. Original failed partial static folder stays in r2, is not reused. Report must disclose2baseline cases from previous allocation on same GPU, not claim all15 from one allocation. Local import-scope check confirms memory() callable and not shadowed. Active recovery monitor updated to r3/219115; no failure-stop policy.


## Verified final result

219115 completed2November07:12:04 Cairo in32m30s, all15cases verified (13new+2hash-pinned reused baselines). Genuinely separate bank has96storages/noaliasing, packed48. Separate peak/end inactive split22.761/1.784MiB vs packed-native63.594/60.347MiB; reserved1870 vs1908MiB. Matched split-attention packed control63.606/60.347MiB,23.632tok/s vs separate23.718, identical token-loss arrays; storage layout explains fragmentation advantage in this workload. Packed-native median27.020tok/s but fullrange13.740–27.644 contains slowrepeat, disclose it. CEgate max0.001048packed/.000825separate below unchanged.003. Independent snapshots,arrays,identities and reuse hashes checked; no retries/OOM. Local r3 FINAL-RESULTS.md has full metrics/ranges/limits. Monitor deleted after verified completion.
