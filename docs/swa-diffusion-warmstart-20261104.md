# Frozen-KV diffusion warm-start experiment

User authorized this experiment with “Go for it” after reviewing the32-update
pilot. Twelve trials: four methods x seeds1729/2718/3141. Preserve the completed
pilot and unrelated campaigns. Use the Bibalex HPC skill and hpc/bibalex_remote.py.

## Fixed scientific plan

Qwen2.5-0.5B pretrained snapshot060db6499f32faf8b98477b0a26969ef7d8b9987;
attention-only FP32; four captured raw training-prefix KV slots fixed throughout
optimization. Same nonzero values and fixed prefix positions in every arm.
No learned mixture, sink parameters, or extra projection/FFN. Frozen KV buffers
count against total attention capacity and remain in a shared source at readout.

Methods: ordinary frozen SWA(total128); wide frozen SWA(total251); abrupt K2
anchored PPR(total128,alpha0.1); gradual K2 anchored PPR(total128,alpha0.1).
Physical window124 gives K2 support247; the wide control has247 physical entries
plus four virtual slots. Per-layer support is not the whole model's effective
context length.

For ordinary conditional physical output Z1, K2 output Z2, physical mass G and
frozen source S, output is WO[G*((1-lambda)*Z1+lambda*Z2)+S]. Gradual lambda is
min(1,completed_updates/128). It starts at exactly ordinary SWA and is1 after128
updates. Training updates129..512 use full diffusion. Abrupt lambda is always1.
The frozen source is injected once, identically in both diffusion arms.

Every trial:512 updates, microbatch1 x512 tokens, accumulation2,524288 input
tokens. Same AdamW configuration, LR2e-5 with32-update warmup then cosine512,
weight_decay0.01, gradient clip1, no auxiliary penalty. Data-order seeds freeze
1024 unique training blocks from indices2..8193; arms within a seed receive
identical orders and token bytes. No repeated training blocks within a trial.
Each seed's four methods are ordered before outcomes; at most four concurrent
jobs. Attention chunk32. All start from the same pretrained backbone, not a
selected pilot checkpoint.

Validation: fixed blocks0..15 at steps0,32,64,128,256,384,512. Validation after a
step uses the scheduled mixture for the number of completed updates. Test:
fixed final512-update weights at lambda1 on64 blocks16..79, disjoint from the
pilot's test blocks0..15. These are fresh blocks of the same previously inspected
WikiText test corpus, not a new corpus. No test-driven selection, early stopping,
extra schedules, or budget extension. Do not infer streaming/retrieval results
from this reset packed-block experiment.

## Correctness and persistence

Tests check mix0 bitwise ordinary-SWA output and gradient equality with and
without gradient checkpointing, dense mixed-readout output/gradient agreement,
mix1 compatibility, schedule boundaries, unchanged parameter counts, and invalid
configuration rejection. Existing diffusion/frozen/SWA/native tests remain.
GPU preflight must pass the original strict full-model frozen-decoder gate and
a separate full-Qwen bitwise mix0 check before any training can run. No gate
tolerances are relaxed to obtain a pass.

Save attention weights, optimizer state, CPU/CUDA RNG, exact identities and all
history every128 updates with atomic replacement. Final checkpoint is fixed512,
not best validation. Final frozen-prefix buffers are separately saved, enabling
independent reconstruction of their hashes. Record losses, gradient norms,
training/next mixture, learning rates, time excluding metric I/O, validation
curves, token-order/actual-token hashes, parameter counts, source/assets and
memory peaks. Recovery uses a fresh attempt directory and an exact-identity
checkpoint; source fixes need a new frozen release. Preserve failed evidence.

## Execution and completion

Remote root `/cluster/users/alex116u1/data/swa-diffusion-warmstart-20261104-r1`;
local `artifacts/swa-diffusion-warmstart-20261104-r1`. Authoritative jobs.tsv names
the gate, dependent12-task training array, and after-any CPU report job. Each
batch sources hpc/hpc_runtime.sh and uses the existing pinned environment.
Training may run only on allocated GPUs. Inspect logs at least20 seconds after
submission and require actual application progression, not merely RUNNING.

At deployment some GPUs were free on Bibalex, but not enough had been verified
for a four-job start. The earlier estimate of2–3 hours assumes four comparable
K80 allocations; it excludes queue delays. Refine using actual progressing
steps and validation/checkpoint overhead. If additional capacity is needed,
MOHESR is authorized, with complete matched seed blocks and separate hardware
timings, pinned assets/precision and its own GPU gates. Do not duplicate trials
or mix raw throughput across hardware.

At completion verify every12 case identity,6144 update records, all scheduled
mixture values, data-order/token hashes, prefix immutability, finite validation
and test losses, arithmetic/paired-seed summaries, and final-checkpoint hashes.
Collect compact evidence locally without downloading model/optimizer files.
Report gradual versus abrupt K2, both versus ordinary and wide frozen SWA,
validation learning curves and limits. The CPU reporter fails on missing cases.
Genuine execution failures require diagnosis and recovery; do not silently drop
outcomes or expand the scientific budget to seek a positive result.

## Submission checkpoint

Authoritative jobs: gate230472; training array230473 (indices0..11,max4);
CPU report230474. Gate completed4November21:37:03 Cairo oncomp002:67 tests
passed,2 optional HF skipped; original decoder maxlogit0.000252724/CE0.000030041;
full-Qwen lambda0 was bitwise ordinary frozen-SWA equivalent. No gate changes.

At21:38:01, trial230473_0 (frozen_wide_swa-seed1729) was actually training on
comp002 with finite initial validation CE2.807388 and progress.json present.
The other11 trials were pending Priority. Four-job concurrency is permitted but
not yet allocated. MOHESR inventory succeeded21:36:34 (no user jobs); a subsequent
TCP connection timed out, so no trials were transferred or duplicated there.

Completion/recovery monitor `verify-frozen-kv-diffusion-warm-start-trials` is
active every15 minutes, quiet on unchanged healthy state. It follows this root
through independent verification, reports meaningful failures/recovery/completion,
and deletes itself only after the final verified report. Existing other-chat
jobs, including the KV-factorial follow-up, are outside this experiment.

## Capacity migration — 4 November, approximately22:14 Cairo

After more than30 minutes Bibalex still provided only one active GPU. Under the
user's existing MOHESR concurrency authorization, eight UNSTARTED cases for
complete seed groups2718 and3141 were moved to MOHESR. Seed1729 (all four arms)
remains on Bibalex. No running allocation was cancelled or duplicated; total
scientific work remains twelve cases. Both clusters receive exactly the original
training orders, model/config/token bytes and captured prefix bytes.

MOH root: `/nfs/slurm/alex005/VirtualSink/experiments/swa-diffusion-warmstart-20261104-r1-mohesr`.
Canonical Bibalex frozen-prefix.pt was copied unchanged and hash-verified.
Cached MOH model/config/data were checked against original asset hashes. Source
trial/model/kernel files are unchanged; only an additional preflight helper is
included in the MOH source manifest. Plans differ only in data_dir and remote_root.
Local `artifacts/swa-diffusion-warmstart-20261104-r1/mohesr/assignment.json`
is authoritative and copied to both remote roots; it records complete scientific
case indices, original pending snapshot, queue-removal evidence and plan hash.

MOH preflight13865 completed22:10:14:69 tests passed, original strict full-model
logit/CE gates passed(maxlogit0.000198364,maxCE0.000044107), and lambda0 bitwise
gate passed, all using the canonical nonzero KV. GPU was A100-SXM4-80GB
MIG1g.20gb. Workers13866 array0..3 execute the moved cases in fresh processes:
worker0 indices4,8; worker1 indices5,9; worker2 indices6,10; worker3 indices7,11.
At22:14:47 only worker0 was running; the other three were pending
QOSMaxJobsPerUserLimit. Thus the current observed concurrency is one job per
cluster, not four per cluster. Do not promise four-way allocation or infer queue
completion times. Future estimates must use actual application progress.

An activation check initially expected per-index sacct CANCELLED rows for
unstarted array entries, but this scheduler removed them without such rows.
The preserved intent proves all8 were PENDING before state-restricted scancel;
post-check proved all8 absent from expanded squeue and every8 application result
directory absent. Activation then resumed and submitted the assigned MOH workers.
No task trained between cancellation and handoff. All intent/evidence is kept.

The frozen Bibalex CPU reporter230474 still expects its original12-case local
plan and will mark8missing after the four retained cases finish. That is expected
after migration, not an execution failure or permission to rerun moved cases.
Final verification MUST merge the two roots using assignment.json, verify each
cluster's own path-containing identities, and separately verify common scientific
fields/source bytes/model/data/prefix. Report paired effects within seed/cluster,
cross-cluster runtime limitations, and separate K80 versus A100 timing figures.
Do not pool raw hardware speeds or call all three seeds a single-runtime study.

At22:15:59, actual application logs confirmed the Bibalex wide seed1729 at
least464/512 updates and MOH wide seed2718 at32/512 with finite validation and
~3.16s recent update time. Both clusters had one progressing GPU allocation.
MOH's other workers were explicitly blocked by QOSMaxJobsPerUserLimit; do not
interpret four submitted workers as four concurrently available GPUs. The
remaining runtime estimate must include this observed cap and queued starts.

## Incremental dual-cluster verification

`python hpc/verify_warmstart_results.py --collect` collects compact evidence and
checks each completed case independently while other jobs continue. It saves
partial-verification.json without claiming the experiment is complete. Once all
cases finish, use `--collect --proof`: the additional read-only remote proof
independently hashes model/data/source/final checkpoints and reconstructs actual
training token-byte hashes with standard-library mmap/struct, without importing
the training or reporting logic. No GPU work runs on login hosts. When all12
cases and proofs pass, it emits independent-verification.json, FINAL-RESULTS.md,
and validation-curves.csv. Review the paired interpretation and learning curves
before delivering the final report and stopping the monitor. An intermittent
collection transport error is recorded; it is not a scientific trial failure.

At22:23:29, wide seed1729 had completed successfully (43m allocation) and the
same-cluster gradual K2 seed1729 was advancing beyond32 updates. MOH wide
seed2718 was beyond160 updates, with the other workers still QOS-limited.
The first completed case passed local independent512-update, schedule,
evaluation arithmetic and final-prefix byte checks; remote checkpoint/asset
proof is intentionally deferred to the final --proof phase. No new failure
or extra scientific run was observed.

## Final independently verified result — 5 November

All12 scientific cases completed their exact512 updates:6144 updates and6291456
input tokens total. GPU work ran4November21:37:22 through5November02:03:16 Cairo
(4h25m54 including limited concurrency/queue serialization). No scientific trial
failed, was retried, or OOMed. Both-cluster compact evidence and independent
remote proofs were collected and fully checked by5November08:20 Cairo.

| Method | Mean test CE | PPL from mean CE |
|---|---:|---:|
| Ordinary frozen KV SWA | 2.59227 | 13.360 |
| Wide frozen KV SWA | 2.53423 | 12.607 |
| Abrupt K2 | 2.74706 | 15.597 |
| Gradual K2 | 2.75251 | 15.682 |

Gradual minus abrupt test CE is+0.004275/+0.005669/+0.006402 for seeds1729/2718/3141.
Gradual activation avoids the initial validation loss spike (initial CE matches
ordinary SWA exactly), but after lambda reaches1 its curve approaches the abrupt
model from above. It gives no final quality improvement at this fixed budget;
both diffusion methods remain worse than ordinary frozen KV in every seed.
Gradual PPL is17.38% higher than ordinary frozen SWA; abrupt16.74% higher; wider
ordinary SWA5.64% lower. This does not prove convergence or isolate oversmoothing
as a mechanism. No further experiment was launched to seek a positive outcome.

Independent verification checked6144 update/mix/LR records, every case identity,
common scientific plan/source/model/data bytes, actual training-token hashes,
all finite validation/test block aggregates, per-case CE/PPL/timing arithmetic,
parameter counts, exact final frozen-key/value tensors, and remote checkpoint
hashes. K80/PyTorch1.12.1 and A100-MIG/PyTorch2.6.0 remain explicitly separated:
each seed's methods are paired within its cluster, with seed/runtime confounding
disclosed. Reset blocks of the same WikiText corpus do not establish streaming
or long-range retrieval performance.

The separate CPU report230474 terminated immediately oncomp090 (Slurm0:53,
recorded Reason=Dependency) without report logs; its underlying termination
cause was not established. Its local-only12-case plan was already obsolete
after migration. The reporting step was recovered by the independent combined
verifier, not by rerunning any GPU trial or changing scientific source/gates.

Authoritative local artifacts under artifacts/swa-diffusion-warmstart-20261104-r1:
FINAL-RESULTS.md, independent-verification.json, validation-curves.csv/.png/.pdf,
final-observation-20261105.json, and evidence/bibalex + evidence/mohesr including
remote-proof.json. Final results and plots were visually reviewed. The monitor
is removed after delivering the verified completion report.

Interpretation note5November: code inspection for the follow-up found that the
old wider-window arm also increased virtual-query RoPE saturation coordinates.
Its measured5.64% PPL gain is therefore a combined width/coordinate-policy effect,
not an isolated causal estimate for physical width. The same-width diffusion
comparisons are unaffected. The new weak-diffusion experiment fixes the sink
coordinate policy across all arms; old sources and raw measurements remain intact.
