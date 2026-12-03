# Frozen-KV intra-layer value diffusion pilot

The user authorized implementation and multiple HPC trials on 4 November 2026,
then clarified that frozen nonzero KV is the intended sink. The earlier
alternating-window three-seed result was frozen streaming PPL22.65455 versus
same-keys/zero-values30.92345 and no-sink31.66654. That result motivates the main
baseline; it does not establish the same advantage on a different Qwen pilot.

## Implementation

Native Qwen/Llama SWA projects Q/K/V once. Causal chunk-banded probability blocks
are constructed once and reused for all hops, retaining gradients through Q/K.
There are no additional learnable parameters. Existing one-hop learned-sink
execution is unchanged. Frozen KV is stored in immutable checkpoint buffers.

Capture four raw KV slots sequentially from the first four training tokens before
optimization. Preserve their nonzero values, fixed RoPE0..3, and saturating virtual
query coordinates. Count those slots against total attention capacity. Captured
buffers remain fixed as the attention projections train; no test-prefix fitting
or recapture is allowed. `frozen_prefix.py` installs the buffers and computes
their scores. `FrozenSinkDecoder` is an independent existing one-hop reference.

For conditional physical transport P, physical gate G, and frozen-source term
S=B*Vprefix, anchored PPR uses Z1=P*V, Z(k+1)=(1-alpha)*P*Zk+alpha*Z1, then G*ZK+S.
Uniform mode averages P*V through P**K*V, then applies G and adds S once.
Original mode implements H0=V; H(k+1)=(1-alpha)*(Aphysical*Hk+S)+alpha*V.
These are explicit alternatives: injecting S once versus each hop is a tested
architectural difference. None guarantees elimination of attenuation in distant
individual paths. Frozen slots are static sources, never updated from future
tokens. The existing packed training backend has no streaming cache interface;
these results cannot be described as a streaming evaluation.

## Frozen pilot plan

24 trials: eight methods x seeds1729/2718/3141. Main methods: frozen-KV SWA;
anchored PPR K2/K4; uniform K4; original recurrence K4. Controls: same captured
keys with values zeroed; no sink; frozen-KV wide SWA. Alpha0.1 is fixed before
outcomes. Every method is attention-only FP32 Qwen2.5-0.5B from the same pinned
pretrained snapshot. No auxiliary penalty. All receive32 updates, accumulation2,
512-token microbatches (32768 input tokens), LR2e-5 and the same warmup/cosine
schedule. Seeds choose frozen data orders; orders match within each paired seed.
Eight fixed validation blocks and16 fixed test blocks; evaluate final weights,
without best-checkpoint selection. This is a small stability/cost/quality pilot.

Main total capacity128 includes four prefix slots and the current real token,
leaving physical W124. K4 has physical support at most493 tokens. Wide control
uses493 physical positions plus four prefix slots (total497). No-sink control
uses128 physical positions at the same total attention-entry budget. Stored
probabilities have at most2*T*W entries per batch/head, with exact causal zeros
inside chunks. Actual GPU memory and timing must be reported separately from
logical attention capacity. No wall-clock speed advantage is assumed.

## Validation and execution

Independent FP64 dense value/gradient oracles cover all recurrences, alpha
endpoints, multiple widths/chunks, nonzero sources, causal support, and prefix
consistency. Tests check one-hop compatibility, unchanged parameter tensors and
counts, frozen-buffer immutability through optimization, gradient flow through
projections, and one-hop agreement with the existing frozen streaming decoder.
CUDA tests exercise dense agreement in FP32. Real-model preflight compares the
one-hop parallel frozen forward to FrozenSinkDecoder through several evictions
on training tokens, with logits atol0.003/rtol0.0001 and per-target CE error<0.003.
Failures stop dependent trials and are preserved; tolerances are not relaxed.

Bibalex active root: `/cluster/users/alex116u1/data/swa-value-diffusion-20261104-r2`.
Local plan, source hashes, jobs and observations: corresponding `artifacts/`
directory. `hpc/deploy_value_diffusion.py --submit` creates an isolated frozen
release and gate-dependent24-task Slurm array, concurrency4, excluding known
unresponsive nodes. Every batch sources `hpc/hpc_runtime.sh`. Use
`hpc/bibalex_remote.py`; inspect logs at least20 seconds after submission and
verify actual application progress. Existing campaigns and environments remain
untouched. Bibalex had idle GPUs, so MOHESR was not needed at planning time.

Each trial preserves source/asset/data-order/prefix hashes, initial/final
validation, per-block test CE, per-step loss/gradient norm/timing, memory peaks,
and final attention adapter. Step timing excludes logging; median excludes first
two updates. A failed run is kept under its original attempt; recovery uses a
new attempt directory with the same frozen scientific configuration. Source
fixes require a new frozen release. Recompute aggregates, matched identities,
budgets and frozen hashes independently before reporting conclusions. Three
seeds and a short pilot do not establish significance or generalization.

## Recovery history

R1 preflight226922 stopped at test collection because the release archive omitted
the top-level package's attention-module imports. No GPU trial trained; dependent
array226923 was blocked/cancelled by Slurm. R1 evidence is retained unchanged.
R2 adds the required attention-package files to the archive; model, diffusion
math, plan and gates are unchanged. New preflight226944 and array226945 are
recorded in r2/jobs.tsv. This is a packaging repair, not a scientific result.

Local validation:56 passed/3 CUDA skipped for diffusion/frozen/native/SWA tests.
Additional existing tests:28 passed; three legacy HF adapter tests refused local
Transformers5.12.1 because they require4.51.3. The HPC pinned environment is the
appropriate place for those adapter checks; no version guard was removed.

R2 preflight226944 completed at09:03:50 Cairo on4November. HPC tests:57 passed,
2 skipped (unavailable optional HF tests); all three CUDA diffusion oracles
passed. Real-model frozen one-hop gate passed over511 training predictions,
including eviction: maximum logit error0.000252724, maximum per-target CE
error0.000030041. Frozen KV has been pinned in root/frozen-prefix.pt and
identity.json. This validates the implementation gate, not diffusion quality.

## Verified pilot completion

All24 trials completed without scientific reruns or OOMs, from09:04:21 to09:29:35
Cairo on4November (25m14s). Output collection and independent aggregate checks
completed in the subsequent user-requested status turn. Local
`artifacts/swa-value-diffusion-20261104-r2/FINAL-RESULTS.md` and
`independent-verification.json` contain the results and verification scope.
All768 update records,384 test-block CE values, paired data orders, identities,
prefix hashes, parameter counts and aggregate/timing arithmetic were checked.

Mean test PPL: frozen one-hop19.42; same keys/zero values22.78; no sink30.82;
anchored PPR K2 37.96; anchored PPR K4 83.05; uniform K4 37.90;
original recurrence K4 95.91; frozen wide one-hop18.14. All diffusion variants
were worse than frozen one-hop in every seed. This32-update reset-block pilot
supports neither a diffusion quality gain nor a conclusion about convergence
after longer uptraining. No additional experiments were launched automatically.
