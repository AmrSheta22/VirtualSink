# Qwen paired-seed launch record

**Completed and independently verified:** 26 November 2026, 17:18 Cairo. All eight checkpoints qualified; 96 development and 216 confirmation cells completed. See [final results](qwen-two-size-mixture-results-20261127.md). Historical entries below preserve launch and progress evidence.

Protocol: [qwen-two-size-mixture-20261124.md](qwen-two-size-mixture-20261124.md).

Active Bibalex root: `/cluster/users/alex116u1/data/qwen-kv-mixture-scale-20261124-v3`.
Scientific source manifest SHA256: `be3a81325f49dd95c6d9f892b50fe49ba41da8c329b800ea19b3e018c1d51da7`.

The first staging attempt omitted a recovery test file. The second included two tests targeting an older, unused Pythia trainer and referenced the science archive under the study directory rather than the shared data directory. Those failures and releases are preserved; no GPU training ran in those attempts. The applicable 18 Qwen/no-warmup/shared-helper checks pass; only the two unrelated Pythia function-extraction tests are excluded. The active release corrects the science archive path and leaves all inherited Qwen scientific code byte-identical.

Initial v3 preparation waited in `folio_wait_bit` while writing random mmap blocks to the shared filesystem. Its dependent jobs were canceled before running. A preparation-only I/O adapter now assembles arrays in RAM and writes sequentially, with the original independent block-by-block checks performed on arrays read back from disk. It changes neither tokens nor order, does not run in training/evaluation, and leaves the frozen scientific release unchanged. Adapter/script hashes and the reason are recorded in `allocation/preparation-io-manifest.json`. CPU preparation's replacement limit is one hour, keeping preparation plus prior attempts within the two-hour campaign allowance.

| Active stage | Slurm job |
|---|---:|
| Preparation |365584 |
| 0.5B numerical/full-length gate |365585 |
| 1.5B numerical/full-length gate |365586 |
| Four paired training allocations / eight runs |365587 |
| Training completion review |365588 |
| Development scoring |365589 |
| Development-only rate selection |365590 |
| Reference confirmation |365591 |
| Statistics and independent audit |365592 |

Training array tasks 0–3 each request exactly one node and two GPUs. Task0 is0.5B/3×, task1 is0.5B/10×, task2 is1.5B/3×, task3 is1.5B/10×. Each launches seeds1729/1730 as separate exclusive Slurm steps, each seeing exactly one GPU. GPU UUID and hostname evidence is mandatory and independently checked after completion.

Initial ETA is 2–4 days after GPU admission, approximately26–28November if admission occurs on24November, plus queue time. Revise from measured full-length throughput for each size. No result is claimed until checkpoints qualify, evaluation completes and `FINAL-VERIFIED.json` passes.

Collect current progress with `python hpc/collect_qwen_mixture_scale.py`. Active jobs are recorded in `jobs-ram-preparation.json`; earlier job records preserve the launch history.

## Verified running state

On24November around09:55Cairo, all eight workers completed finite optimizer updates. Their first-update logs confirm the full requested K/V rates, with nonzero changes in both K and V; no warmup. All four paired allocations have verified matching hostnames and distinct GPU UUIDs. Evidence is saved as remote `STARTUP-VERIFIED.json` and local `startup-verification.json`.

| Model/rate | Node | Seeds |
|---|---|---|
|0.5B / K3e-4, V3e-3 |comp006 |1729,1730 |
|0.5B / K1e-3, V1e-2 |comp014 |1729,1730 |
|1.5B / K3e-4, V3e-3 |comp009 |1729,1730 |
|1.5B / K1e-3, V1e-2 |comp010 |1729,1730 |

Both sizes passed the official-HF pretrained parity and cached-reference gates, plus three discarded finite2048-token/accumulation2 updates at the highest rates with the backbone unchanged. Probe peak allocated memory was2.55GiB for0.5B and6.97GiB for1.5B. Initial training logs show approximately20–21seconds/update for0.5B and35–36seconds/update for1.5B. This implies roughly23–26hours and41–48hours of training respectively, before checkpoint qualification and development/confirmation. Updated full-results estimate:26November afternoon/evening Cairo, subject to queueing and later measured throughput. These are startup measurements, not quality results or final stability claims.

## 25 November progress and evaluation overlap

At09:42Cairo, both0.5B/3× seeds completed and passed checkpoint qualification. The0.5B/10× seeds reached3,980/4,061 of4,096updates; all four1.5B runs reached2,379–2,433updates (about59%). No divergence recorded. Completed0.5B runtimes were23.4–23.7hours. The larger runs remain at approximately35–36seconds/update, projecting training completion early26November.

After independently rechecking the finished0.5B pair's checkpoint hashes and cached qualifications, development task365589_0 was advanced to depend only on the remaining0.5B training pair365587_1. It can evaluate0.5B while1.5B training continues. The1.5B development dependency, global selection barrier and confirmation barrier remain intact. No new allocation was submitted and no scientific source, data, target, learning rate or resource cap changed. Full before/after scheduler evidence is in `allocation/early-qwen05-development.json`. Full-results ETA remains26November afternoon/evening Cairo, queue permitting.

## Historical baseline validation requested on25November

The original0.5B joint-KV recipe (K1e-4/V1e-3,4.2M books,100-step warmup) has historical development post-eviction CE2.9498920468014194, PPL19.103891290740115, averaged across four books and three seeds. Those development books are validation/13089,16959,1925,2383, whereas the new study uses validation/23956,24360,25066,27688. Their raw PPL values therefore cannot be subtracted as a matched improvement.

On the user's request for a baseline comparison, supplemental Bibalex job367958 rescored the archived original1× checkpoints for seeds1729/1730 and natural StreamingLLM on all twelve current development documents, without retraining. Historical checkpoints were read from MOHESR storage, but all new computation runs on Bibalex. Model weight hashes and the four core inference-source hashes matched the current study before transfer; each historical checkpoint's SHA and original qualification were verified. The job requalifies each checkpoint under the current Bibalex decoder before scoring. Results, provenance and logs reside under `controls-original1x-qwen05-v1/`, separately from the original candidate evaluations. Selection and confirmation rules remain unchanged.

This adds at most8GPU-hours within the existing32GPU-hour development cap, and uses one paired evaluation node while the existing0.5B development evaluation uses the other. Initial ETA is2–4hours after admission. It compares complete recipes because training data, token budget and schedule also changed; it is not an isolated1× versus higher-LR optimization control. There is no historical1.5B full-KV recipe checkpoint in this baseline import.

**Canceled at the user's explicit request:** job367958 was canceled while pending, with zero runtime. No baseline rescoring ran. Do not resubmit this supplemental job without a new user request. The original eight-run study and its existing evaluation jobs continue.
