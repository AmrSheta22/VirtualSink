# Launch record

**Final status:** completed and independently verified at12:00 Cairo on22November. See [completed results](weighted-single-mixture-results-20261123.md). The entries below preserve the launch history.

Scientific protocol: [weighted-single-mixture-optimization-20261119.md](weighted-single-mixture-optimization-20261119.md).

Active remote release: `/cluster/users/alex116u1/data/pythia-weighted-mixture-optimization-20261119-v2`.
Scientific source manifest SHA256: `5b9c06f1e10b55fe14621c5bf36864d4591024f157e32276e6a98f7974d9acc3`.

The initial preparation allocation 358800 failed before application execution on comp033 (signal53, zero elapsed time, no output). Its evidence and the original dependency graph are preserved. Retry preparation 358808 completed on comp038 at 18:56 Cairo on 19 November. All15 pinned-environment tests passed; all18 fresh documents and both16.8M input-token streams were prepared. Reducing the CPU allocation from40GiB/8allocated cores to10GiB/2cores allowed prompt admission. All old experiment releases remain unchanged.

At launch, healthy GPU nodes were largely occupied by CPU-only jobs, leaving one free CPU core per node while GPUs remained free. Original paired allocations could not fit. The operational amendment uses one CPU, one GPU and7GiB host memory per independent worker, with at most five workers/five nodes concurrently. This stays within the original node/GPU ceilings and preserves scientific sources, data, initial tensors, updates, optimizer settings and total GPU-hour caps. The revised expected completion is60–75hours after training admission, plus queue time, pending measured throughput. Operational scripts and their hashes are saved in `allocation/single-allocation-manifest.json`; no frozen scientific release was edited.

The v1 export preflight stopped on one of3,219,456 logits (maximum difference0.00334, tolerance0.003 plus relative0.0001). The cause was different RoPE cache histories: full2048-token training reaches position2048 and regenerates the inherited CPU-built2048-entry cache on CUDA, whereas a fresh64-token forward initially reuses the original cache. V2 independently warms the reloaded model's cache to the same length, records the before/after errors and requires bitwise-equal rotary caches before rechecking the unchanged logit tolerance. Raw exported KV and backbone weights must be identical. Only the gate function changed, verified by AST comparison; all training and serving functions remain identical. The v1 failed release is preserved and no optimizer study ran before this repair.

V2 qualification passed at19:10 Cairo. Cache-aligned export logit errors were exactly0 for both direct and MLP. The official cached oracle also had exactly0 maximum error over1,153tokens including eviction. Both methods completed two finite full-length update probes with the backbone unchanged. The inherited mixed parallel-versus-cached diagnostic reported maxlogit0.006685, relativeL2 0.0001801 and targetCE0.001226; its original0.001targetCE threshold was exceeded, which is nonblocking under the frozen protocol. This mixed diagnostic differs from the blocking official cached oracle and is retained in `validation.json`.

| Stage | Active job |
|---|---:|
| GPU qualification | 358842 |
|20training runs |358843 |
| Completion review |358844 |
| Development evaluation |358845 |
| Rate selection |358846 |
| Fresh confirmation |358847 |
| Statistics and independent audit |358848 |

Training is conditional on qualification. Confirmation is conditional on sealed development selection. Full pipeline outputs are not available until `FINAL-VERIFIED.json` passes. Run `python hpc/collect_weighted_mixture_status.py` for current progress; it also retrieves verified results and generates PNG/SVG/PDF comparison graphs after completion.

Status at19:12 Cairo on19November: preparation and GPU qualification complete; all20training tasks queued by priority, no training metrics yet. Slurm currently estimates first admission20November12:24 Cairo. The60–75hour compute estimate implies approximately23November00:00–15:00 Cairo if downstream stages are admitted promptly. Scheduler estimates can change and additional queueing is not included in that window.
