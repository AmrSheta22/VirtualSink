# Alternating 512 / 2048 attention — staged Bibalex experiment

User authorization: 27 October 2026. Run small feasibility/stability jobs first,
then advance automatically only on promising or near-equivalent results.
Use Bibalex HPC; preserve all unrelated jobs and uncommitted work.

## Interpretation and hypothesis

The requested architecture is sequential attention layers alternating local512
and wide2048 causal windows, starting with512. This is ordinary token attention,
without summaries, compression, virtual sinks, or additional layers. A window
includes the current input token. Every arm has identical parameter count.
400,000 is the number of continuous next-token evaluation predictions; it is
not a claim of400K directly addressable context or a400K training segment.

Backbone: pretrained HuggingFaceTB/SmolLM2-135M, revision
93efa2f097d58c2a74874c7e644dbc9b0cee75a2 (30 Llama layers, hidden576,
9 query heads/3 KV heads, ordinary RoPE theta100000, original context8192).
Official config: https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/config.json
This tests a small real pretrained architecture rather than interpreting random
model equivalence as evidence of preserved language ability. Native full causal
attention is the original architecture; SWA is an imposed architectural change.
We do not claim this reproduces the latest Qwen architecture.

## Immutable release and data

Local root: artifacts/alternating-windows-20261027.
Remote root: /cluster/users/alex116u1/data/alternating-windows-20261027.
If state.json contains active_attempt/active_state_path/active_remote, use that
replacement isolated attempt. The operator automatically selects that attempt
for status/advance. Attempt1 gate stopped before training because PyTorch1.12
rejects uint32 tensor construction; attempt2 explicitly casts probe IDs to
int64 and reuses the already verified model/data read-only. Preserve attempt1
logs and canceled dependencies. The active release also runs six negative/
positive scaling-gate tests in addition to the14 attention correctness tests.
Source and model/data SHA256 hashes are saved and verified by GPU jobs.
Deployment uploads a frozen tar release without changing any existing checkout
or publishing to GitHub. Runtime comes from the previously validated Bibalex
release, activates the PyTorch1.12 K80 environment, and requires Slurm.

Preparation is a CPU Slurm job. Download the immutable model snapshot, and
reuse existing FineWeb-Edu training IDs only after exact tokenizer model and
added-token agreement with the original cosmo2 tokenizer. Verify the corpus
hash. Select nonrepeating4096-token segments with a seed-specific shuffled
permutation, identical across arms within each seed. Full backbone training,
FP32, AdamW LR2e-5, decay.01, eight-update warmup, cosine schedule to10% LR,
global norm clip1. Training context4096 exceeds both local windows.
No sinks or auxiliary losses. Log unclipped gradient norm, loss, step time,
token count, validation loss, and CUDA peak allocated memory.

Retokenize the already-pinned PG19 validation and test book text with this
model's tokenizer. Preserve book boundaries and text hashes. Evaluation is
EOS-separated concatenated books without cache resets at document boundaries;
it is a continuous processing stream, not a single natural400K-token document.
Validation chooses the gate. Do not evaluate test before the large run.
Previously inspected public PG19 books are a limitation, not a pristine new
benchmark. FineWeb/PG19 corpus separation is not a near-duplicate guarantee.

## Stages and advancement

1. CPU preparation, then GPU correctness gate. Run the independent dense-mask,
   causality, gradient and repeated-eviction tests. On the actual checkpoint,
   compare parallel/cached hidden states over2177 tokens crossing2048 eviction
   for all three finite-window arms. Run two full4096-token forward/backward
   optimizer updates per arm and checkpoint/reload model and Adam state.
2. Short pretrained pilot: alternating512/2048, all2048 baseline, all512
   control. Seed1729,64 updates, accumulation2,524288 predictions per arm.
   Fresh identical pretrained weights for each arm. Save fixed final updates;
   no best-checkpoint selection. Evaluate8 held-out4096-token reset segments
   and a32768-prediction continuous validation stream both before and after.
3. CPU decision job. Require all64 updates of all3 arms, matching source
   hashes, finite metrics, final8 training losses averaging no more than5%
   above first8, and final held-out block CE no more than.01 nats worse than
   initialization. Alternating final streaming CE must be within log(1.03)
   nats of trained all2048 for overall, post2048 eviction and beyond20480
   regions. Overall must also be within3% PPL of the frozen all2048 baseline.
   Exact validation targets must match. Missing/failed results cannot pass.
   A passing pilot is feasibility evidence, not statistical noninferiority.
4. The30-minute chat heartbeat inspects real logs, accounting, correctness
   and pilot-decision.json, then invokes `advance` only after the gate passes.
   It must first confirm there is no prior large submission/advance.lock.
   No larger job is prequeued before that decision.
5. Larger matched experiment: same135M backbone, three data-order seeds
   1729/2718/3141,256 updates, accumulation4,4194304 predictions per arm/seed.
   Arms: alternating512/2048, all2048, all512, original full causal attention.
   Every run restarts from the same immutable pretrained snapshot. Total
   larger training budget50331648 predictions across12 jobs. Array throttle2.
6. Evaluate fixed final checkpoints on held-out test. The9 finite-window
   models plus a frozen pretrained all2048 reference each process exactly
   400000 continuous targets. Cache raw keys and use cache-relative RoPE;
   ordinary RoPE preserves pairwise distances and avoids absolute400K phase
   extrapolation. Retain at most window-1 entries between chunks; each query
   attends to at most window entries including itself. Report retained K/V
   elements separately from temporary chunk/score storage.
7. All13 models also use the same48 independent8192-token reset segments
   (393216 targets). This provides a fair common context protocol against
   the separately trained original full-attention control. Full attention
   over a400K retained history is NOT evaluated. Never mix reset-segment
   scores with continuous-stream scores in the primary comparison.
8. Final report: paired CE/PPL differences by training seed, overall,
   post-eviction and beyond-ten-window regions, frozen reference, full
   attention common-context comparison, timing and memory. No claim of
   long-distance retrieval solely from PPL; a dedicated retrieval benchmark
   would be needed. Three data-order seeds share the same test stream.

## Operations and recovery

From the repository root:

```powershell
python hpc/deploy_alternating_windows.py start
python hpc/deploy_alternating_windows.py status
# Only after actual complete pilot results pass the declared gate:
python hpc/deploy_alternating_windows.py advance
```

Every submission requires a log inspection at least20 seconds later. An ID
alone is not execution confirmation. The scheduler should inspect actual
metrics and sacct for this experiment; shell heartbeats alone cannot establish
training progress. Stay quiet while queued/unchanged. Notify on a meaningful
stage transition, failure, completion or required user action.

GPU jobs checkpoint full model, Adam, completed step and RNG after every update.
USR1/TERM requests stop after a completed update and save. An incomplete job
does not get complete.json. If time-limited, resume only unfinished tasks from
last.pt in a fresh Slurm allocation with the same release and identity, then
repair dependencies for decision/evaluation/report jobs that were canceled.
Never treat exit0 with incomplete steps as scientific success. Append and
inspect recovery job IDs rather than overwriting prior accounting. Completion
markers make finished tasks idempotent. advance.lock blocks duplicate large
submissions; inspect partial submissions before any retry. If the pilot fails
the quality gate, report it and do not enlarge the experiment or quietly tune
the threshold. Pause the heartbeat once all authorized stages are reported.
