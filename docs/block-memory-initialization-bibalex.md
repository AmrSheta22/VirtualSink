# Stronger memory-read initialization — 24 October 2026

Authorized comparison: two fresh Qwen2.5-0.5B block-memory pilots with content
role biases -4 and -2. The completed -8 pilot is a historical reference only;
no new -8 training arm or new null-only training arm is submitted.

## Controlled settings

Each starts from the identical pinned pretrained revision
`060db6499f32faf8b98477b0a26969ef7d8b9987`, not the previous trained checkpoint.
The only model initialization change is filling all three content-role biases
with the selected value. Null bias remains -8 and null query weights remain
zero at initialization. Random pooling query, pretrained tensors and RNG state
are unchanged by configuration. Null parameters remain trainable as before.

All other settings match the reference: seed1729, memory-only AdamW0.01,
frozen backbone, physical window128, eviction block128, two256-token segments
per connected update,128 updates, same ordered corpus and document resets,
same validation/test articles scored in full, same content/role/FIFO ablations.
The prior runs processed63,724 predictions; the new runs must reproduce the
same training cursor and token count. Fixed final checkpoint with no test-based
selection, checkpoints every16 updates,12-hour Slurm limit per job. No automatic
resume is implemented; incomplete jobs must not be reported as completed.

## Diagnostics and checks

Record initial and final fresh-state probes on the first512 train-document
tokens. These do not update weights, consume RNG state, or enter the training
token budget. Save per-layer/head null/mean/importance/free attention, both over
the whole probe and after first memory publication. Save snapshot RMS norms for
physical keys/values and pooled keys/values, plus role and null biases.

During training, save token-weighted role attention by layer/head at every
update. Full-article evaluation additionally retains that breakdown and snapshot
norms for every segment. These diagnostics do not measure attention by slot age
or memory-output vector norms; increased attention alone is not evidence of
semantic memory. Compare held-out CE and zero-value/read-disabled interventions.
The test articles have already been inspected in the reference experiment, so
this is an exploratory comparison, not independent confirmation.

32 local tests passed. New checks verify that only role bias changes, configuration
and probes preserve RNG/parameters, the softmax odds change by the expected
factor, probe attention and norms agree with direct arithmetic, and detailed
diagnostics preserve evaluation scores. Each Slurm job reruns all32 tests.

The architecture/backbone/data modules are byte-identical to the verified GPU
gate217401. Deployment checks their SHA256 identities before reusing that gate;
no additional pretrained gate training is run. Frozen source, runtime, corpus
manifest and gate identities are saved and checked. The runner only accepts
memory biases -4 and -2.

## Jobs and collection

- Bias -4:218060.
- Bias -2:218061.
- Both target comp002, which ran the reference successfully; comp013/016 excluded.
- Each batch script sources the frozen `hpc/hpc_runtime.sh` inside Slurm.

Local artifacts: `artifacts/block-memory-init-qwen05-20261024-r1`.
Remote root: `/cluster/users/alex116u1/data/block-memory-init-qwen05-20261024-r1`.
Previous experiment files are preserved.

Collect progress with `python hpc/collect_block_initialization.py`; add `--scores`
to download complete evaluation losses and detailed attention diagnostics.
Submission alone is not execution confirmation: inspect stdout/stderr at least
20 seconds after submission and verify STARTED/ENV_READY and training activity.

Both jobs have STARTED/ENV_READY/RUNNING markers on comp002. Stdout/stderr were
checked more than20 seconds after submission. All32 cluster numerical tests
passed in each allocation (5.19 seconds for bias4 and4.85 seconds for bias2).
Each emitted `initialization_training_start` with the correct role bias, null
bias -8, seed1729 and fresh-pretrained flag. Both stderr files were empty.

Both initial512-token probes completed successfully. Mean total content-memory
attention across all positions/layers/heads was0.9658% for bias -4 and2.5809%
for bias -2. These include255 positions before any summary can be read and are
not directly comparable to the old whole-test usage averages. This confirms
different initial memory access; it does not establish a quality improvement.

Both completed their first512-token optimizer update successfully. Bias -4 had
finite CE5.05888 and gradient norm1.62192 (75.22 seconds); bias -2 had finite
CE5.00528 and gradient norm1.34433 (78.91 seconds). Training cursors agree at
[0,512]. Post-publication initial content-memory mass was1.924% and5.142%,
respectively, on the same257 probe positions. Both jobs remain running with
empty stderr at this observation. First-update CE is not a held-out result.
