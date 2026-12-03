# Bibalex execution amendment: fixed-sink SWA reader

The user requested moving the queued MOHESR experiment to Bibalex and explicitly
authorized using the fixed Bibalex-trained checkpoint for all three arms when the
original MOHESR checkpoint could not be retrieved. Freeze this amendment before
any task evaluation. Original port release `ppr-swa-reader-20261110-bibalex-r1`;
execution recovery `ppr-swa-reader-20261110-bibalex-r2` is described below.

The scientific comparison remains exactly local / oracle / direct from
`ppr-swa-reader-20261109-r1`. Preserve its original reader, scoring, answer parser,
dataset generator, analysis and reporting source bytes. Use its same144 input/arm
cases, 12 backgrounds, both fact orders, two labels, original sinks, SWA128
throughout context, two GLOBAL remote blocks, intervention layers16..23, and
generation/candidate rules. No sinks-off or PPR arm is added.

## Explicit checkpoint change, fixed before outcomes

Use Bibalex's completed `temporal-ppr-block-routing-20261104-r3`,
`results/frozen_budget_swa-seed1729/attempt-1/adapter.pt`, from the same24-update
wider-SWA recipe. This is a different fixed training realization from MOHESR's
checkpoint, not a byte-identical transfer and not an extra independent training
seed. Use it in ALL three arms without additional training or selection.

* Pretrained base file SHA:88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342.
* Adapter file SHA:8b78867cd9e5d708ff27d9bf049e10f0bb75951366b3260c49401424dd049ac3.
* All291 HF state tensors SHA:5b0cf9a4e9466b0fc5626fa68c1ad1d865c05ba27ffcb142050559f80d30af5f.
* Original frozen sink tensor SHA remains ce65e834f82cc3feb40c9e50d442cabdb2e09e7b3ff39fbe8bfefff5ff954ac6.

Verify each file and the fully loaded HF state before a forward. Earlier numeric
outcomes from the MOHESR checkpoint do not automatically apply to this one.
Keep the earlier releases and negative outcomes intact. Attempt to cancel the
old queued job14479; record a connectivity failure honestly if it cannot be
confirmed. Do not cancel any unrelated account jobs.

## K80 compatibility and pre-outcome gates

Bibalex currently exposes K80 GPUs. Use an isolated PyTorch2.0.1+cu117 runtime
with sm37 support, Transformers4.51.3, Tokenizers0.21.4 and NumPy1.26.4. Leave
existing cluster environments unchanged. No Triton/FlashAttention is required by
this gathered-math reader. HF's Qwen source remains exactly
1760c628019995d3564c8572be6c5149f488b6c3aa95ceda16099c2516e146ff.

The API adapter flattens the leading batch dimensions of gathered attention,
makes Q/K/V and masks contiguous, and calls Torch2.0's math SDPA with unchanged
standard1/sqrt(head_dim) scaling. Nonstandard scaling/options are rejected. It
adapts the modern math-backend context API to the older context. The GPU HF model
uses eager configuration to avoid requesting HF's unsupported-version SDPA
dispatch; all actual reader attention methods are replaced by the same frozen
sparse adapter. Do not patch HF's version guard or its source.

Run all eight portable sparse-reader tests, including independent dense-mask
comparison, future/local exclusion, exact global-two-block token-max, context
invariance, cache/fork isolation and noncontiguous multi-batch API parity. Their
tiny HF config uses eager dispatch only; the sparse attention source is unchanged.

Before scientific data, generate full-vocabulary reference logits from the SAME
Bibalex weights/sinks with original PyTorch2.6.0+cu124 CPU math SDPA and HF4.51.3
inside the Slurm allocation. Use a fixed256-token diverse synthetic context and
three-token suffix; no task prompts, outcomes, gate thresholds or training enter
this reference. Compare K80/Torch2.0 against those CPU logits for all three arms,
including argmax, and verify packed versus incremental suffixes. Preserve the
registered combined atol=rtol=1e-4. Diverse synthetic tokens avoid the tied content
rankings of the earlier constant-token cache fixture. No tolerance is relaxed.

Only then execute the unchanged144-case scorer. A numerical parity failure is
reported and prevents scientific inference; do not relabel it as task failure or
tune tolerances until the gate passes. CPU/GPU logits and gate metadata are saved.

## Resource and reporting rules

Use Slurm account g.alex116, partition gpu, one GPU, and source
the frozen `hpc/hpc_runtime.sh`. Maximum3 GPU allocation hours for this migrated
experiment, including CPU reference and GPU startup tests. Prior StageA allocation
was12,115 seconds; cancel/check the old MOHESR job to prevent duplicate spending.
Do not silently reset the original study's compute budget. Environment/package
preparation is isolated and performs no model inference on login nodes.

Keep the original primary oracle-minus-local generated accuracy, minimum useful
effect5 percentage points, all secondary oracle/direct and NLL/choice endpoints,
both-order/family results and background-clustered exploratory uncertainty. No
automatic PPR or confirmation run follows. This is one development checkpoint;
successful runtime/bookkeeping gates do not establish scientific confirmation.

## Single infrastructure recovery, before any task outcomes

Job273478 on comp008 was cancelled after326 allocated seconds. Its batch shell
was sleeping in BeeGFS `SocketTk_poll` with the runtime source file open; stdout
and stderr remained empty, no Python process existed, and no reference or task
outcomes ran. Preserve that release/logs and this allocation charge. Recovery r2
uses idle comp004, excludes comp008 and comp013, and sources the byte-identical
established r3 runtime file (SHA2efcc70060fbb1beffc03a33de68ce680c6409ab7f25a15f221711e5327736fc).
All scientific settings, tolerances, checkpoint and datasets remain fixed.
Reuse the isolated prepared environments without overwriting the failed release.
The remaining diagnostic allocation is10,474 seconds (2h54m34s), with12,441
prior StageA seconds including the failed326-second allocation. This consumes
the single permitted execution-fault recovery; it does not reset the3-hour cap.

## User-directed unrestricted placement attempt r3

After both allocations stalled before Python, the user instructed: "don't
restrict the node choice on bibalex". This explicitly overrides the skill's
default comp013 exclusion as well as the temporary comp008 exclusion and fixed
comp004 assignment. Release r3 has neither a nodelist nor an exclusion list;
Slurm chooses any eligible GPU node. Requeue is disabled.

This new user direction authorizes one additional placement attempt, not an
automatic retry series or reset of the budget. Preserve r1/job273478 and
r2/job273479, charged326 and661 seconds respectively, with zero scientific cases.
The remaining allocation is9,813 seconds (2h43m33s); prior known StageA allocation
is13,102 seconds, excluding the unverified MOHESR job14479. All scientific source,
weights, original sinks, cases, endpoints and numerical tolerances are unchanged.

A30-second read-only startup probe checks the shared runtime and activation file
before imports. Its child is forcibly stopped after a further3 seconds if needed.
A timeout is an infrastructure failure, never an accuracy result. No automatic
retry follows a failure. The normal batch still sources hpc/hpc_runtime.sh and
must pass full-model CPU/K80 parity before any task outcomes.
