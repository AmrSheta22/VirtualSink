# Node-local solution to Bibalex shared-storage stalls

The user directs completing an operational workaround, with no restriction of
Slurm's node choice. Executable release `ppr-swa-reader-20261110-bibalex-r5` preserves the
approved fixed Bibalex checkpoint and the same 144-case local/oracle/direct
comparison. No sinks-off arm, new model, answer rule, read budget, layer or PPR
condition is introduced. Earlier failed allocations and their costs stay visible.

Package the already prepared exact GPU Torch2.0.1+cu117 and CPU Torch2.6.0+cu124
installations, Python3.12 base, HF4.51.3, original code/data/sinks and approved
weights on the login host. This preparation only reads/copies files; it does not
run model inference there. Credentials are never packaged. Slurm sbcast sends
the payloads to compute-node /tmp through Slurm, avoiding BeeGFS reads there.

The batch runs from /tmp with node-local stdout/stderr. It creates genuine local
venvs, sources the byte-identical hpc/hpc_runtime.sh, and stores caches, fixtures,
scores and reports locally. Runtime ELF search paths may be relocated; compiled
.text and .rodata sections must remain identical. Python package source and model
tensors remain unchanged. The canonical protocol is retained; a derived execution
protocol may change only asset/input locations and reduce the available compute
budget. Every source, input and weight hash is checked before scientific data.

After relocation, run the same CPU-reference, portable reader tests and full-model
CPU/K80 parity gate with unchanged combined atol=rtol=1e-4. Their success permits
the original scorer to run; it is not scientific confirmation. Nothing is selected
from task outcomes. All task families/orders and background-level uncertainty
are retained. No optimized-serving or bounded-memory claim follows.

Read progress through Slurm job steps, not the broken shared log path. Return a
compact source/protocol/score/fixture/report archive through Slurm to login-node
/tmp and then to the local workspace. Do not include model/runtime payloads in
the returned evidence archive. The batch waits briefly for the collection
acknowledgment and exits with the actual worker status.

No nodelist, exclusions or requeue. The previous three failed allocations cost
326+661+172=1,159 GPU seconds. At most9,600 additional allocated seconds (2h40m)
fit inside the remaining9,641 seconds of the original3-hour diagnostic pool.
Prior known StageA allocation is13,274 seconds, excluding MOHESR job14479 whose
cancellation/status remains unverified. Preparation is not an excuse to reset
the compute budget. Runtime packaging, transfer and validation overhead within
the allocation are charged to it. Scientific source/equations stay frozen.

Prelaunch r4 preparation (zero GPU allocation, zero task outcomes) exposed two
HF4.51 import-time requirements missing from Torch2.0.1. The r5 compatibility
layer maps compiler.disable to native Dynamo disable/skip semantics and provides
an opaque unsupported-FP8 registry descriptor. That descriptor is not a dtype:
attempted tensor creation with it must fail. No FP8 arithmetic/quantization or
dtype fallback is enabled. All actual model and sink tensors must be FP32 and
match their fixed state hashes. HF source, reader/scorer equations and the
CPU2.6 reference remain unchanged. Metadata-only import probes pass from local
disk with no /cluster paths in sys.path or loaded shared libraries.
