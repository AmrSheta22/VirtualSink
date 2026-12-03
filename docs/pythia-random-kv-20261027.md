# Random empirical virtual KV — 27 October 2026

The user explicitly requested random KV virtual sinks based on the measured distribution conclusions, followed by evaluation on the same article. Current remote root `/cluster/users/alex116u1/data/pythia-random-kv-20261027`; local artifacts `artifacts/pythia-random-kv-20261027`. Authoritative jobs.tsv: evaluation array218406 indices0/1/2 map to seeds1729/2718/3141, concurrency2, pinned comp003; CPU report218407 afterany all seeds. No automatic requeue; exclude comp001/004/005/013/014/015/016. All code and dependencies frozen/pinned; existing experiments and environments unchanged. Use Bibalex HPC skill and hpc/bibalex_remote.py.

## Random initialization

Primary scheme is random COORDINATE PERMUTATION, not Gaussian sampling. The only fitted reference is the corrected TRAINING-prefix raw KV checkpoint from pythia-prefix-kv-20261025-control-repair/initial.pt, SHA c2eb8ca36cf3f763c1fb31ac9f21e4f071979bab57c74cf566f610155de2230c. No test-prefix vectors or test losses determine initialization or seed selection.

Independently per layer/head and independently for K versus V, permute K coordinates within its16-dimensional rotary and48-dimensional non-rotary partitions; permute V over all64 dimensions. Share one permutation across all four slots to preserve their measured near-duplicate structure. This preserves each vector's entire empirical coordinate multiset, mean, SD, RMS, L2 norm, and raw within-bank slot similarities. It destroys learned directional alignment and does NOT preserve the learned joint geometry/covariance with queries or output projections. This is a controlled test of whether empirical marginal statistics are sufficient; it is not a claim that all random distributions or initialization methods are equivalent.

Pythia410M original pretrained FP32 backbone frozen, all parameters frozen, no optimization. Four full-valued virtual KV slots/head/layer;196608 coordinates/0.75MiB payload; RoPE0-3, standard joint softmax,1024 total saved cache/four virtual+1020 recent entries,1025 transient. Same decoder/scaling/precision as the validated captured-KV control.

## Validation and evaluation

Each seed checks exact coordinate-multiset and key-partition preservation, per-vector means/SDs/norms and nonidentity; saves coordinate-permutations.npz, initial.pt, identity.json and initialization-statistics.json. It validates against independent official HF raw-key cache seeded with the same arbitrary random KV over1153 predictions including eviction, unchanged atol.003/rtol.0001 and target CE difference<.003. This is inference-only; no unrelated parallel TRAINING-forward gate is required or claimed. Then caches reset and the seed scores the complete SAME first PG19 book000 (62581 input token IDs/62580 next-token predictions), including front matter, with no injected BOS/EOS/cross-book targets.

manifest.json pins the complete article token-ID hash, model/data assets, fitting checkpoint and all saved baseline identities/complete/loss hashes. Reference FIFO, natural StreamingLLM, fixed physical prefix, captured frozen virtual KV, original trained KV and original zero-value ablation are reused from verified outputs but sliced to the identical first62580 targets. Do not compare the new article results against full400k/17.8 PPL as if these were identical evaluation regions.

Per-seed results/seed{1729,2718,3141}: status.json, validation.json, progress.json, complete.json, losses.npy and initialization artifacts. Primary post-eviction is zero-based1024 onward, pre region first1020, beyond10windows begins10240, last16384 targets also reported. Mean virtual attention is measured for each random seed over this article; old400k reference attention averages are not article-matched.

CPU report verifies all three seed outputs, same target identity, finiteness/aggregates, unique random initializations, oracle gates and pinned baselines; writes REPORT.md/statistics.json on success or INCOMPLETE.json if missing. Show all seed results and the random range; aggregate using mean CE then exponentiation, not arithmetic mean of per-token perplexity. Three random draws on one previously inspected book are not a confidence interval or new-corpus evidence.

## Initial scientific checks

Local distribution invariants passed for all three seeds. Maximum vector SD/norm discrepancies are floating-point summation noise (<1e-12/<1e-10). Mean cosine to captured vectors: K0.03657/0.03294/0.03683 and V0.00854/0.01015/0.02107. Thus marginal distributions match while directions differ. Runtime estimates from prior measured inference: approximately1hour scoring per seed, plus independent oracle/startup and queue time; two concurrent allocations imply roughly2hours for three draws, but refine using actual allocation and measured throughput.

Monitor read-only every3hours, honoring the user's earlier ongoing-update request. Report errors promptly; never auto-resubmit/change jobs/source/environments or restart old intentionally cancelled jobs. At completion verify all outputs, copy small reports and create a same-article moving-perplexity comparison plot if useful. Report final outcome and stop the monitor. Keep other monitors and chat unchanged.

## Verified startup and initial timing

At09:18 Cairo27October, seed1729 (array218406_0, actual Slurm218408) was scoring on comp003; other two seeds remained priority queued. Its independent oracle passed1153 predictions including eviction with maximum logit and target CE errors0, taking114.27seconds. First512 scored predictions took28.45seconds (0.05558seconds/prediction); early extrapolation about58minutes remaining for that article, subject to full-cache throughput. This is not a final perplexity result. One active GPU means all-three completion may take roughly3hours rather than the2hour two-GPU estimate, plus queue/startup overhead.

Three-hour heartbeat automation `pythia-random-kv-same-article-results` is active on this chat, follows218406/218407, and will independently verify/report the final comparison before stopping. Other monitors are unchanged.
