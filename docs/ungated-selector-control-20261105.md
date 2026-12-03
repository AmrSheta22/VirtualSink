# Ungated semantic top-k versus ungated PPR

This closes the missing training control exposed by the gate-crossover diagnostic.
Three semantic top-k models train without log-gate biases. Three ungated PPR K8
models rerun from scratch as reproduction controls. Every run uses the unchanged
A100/Triton pilot runtime, original Qwen2.5-0.5B initialization, canonical frozen
KV file, 24 optimizer updates, 512-token sequences, attention-only parameter
groups, LR schedule, clipping and seed-specific training order. The only semantic
arm change is `gate=none`; no larger training budget or selector tuning is used.

No existing pilot or crossover release is edited. A new directory holds the
matched plan and results, with read-only use of the original release/assets via
symlinks and hash checks. PPR controls must reproduce original training CE,
gradient norms, learning rates, original evaluation scores and trained attention
tensors exactly before the experiment can report success.

All six new checkpoints are scored on the original four validation/eight test
blocks. They and the three original budget-matched wider-SWA checkpoints are also
scored on 16 additional validation and 32 additional test blocks, selected using
fixed RNG seeds before training, excluding the pilot's previously scored block
indices. Every model receives the same additional blocks. These blocks remain
from the same previously used corpus; they are not document-disjoint or evidence
of cross-corpus generalization.

All inference is ungated for the new semantic and PPR arms. Wider SWA retains
its original causal attention and identical frozen-prefix coordinates. Reloaded
checkpoint scores must reproduce their saved pilot scores within fixed CE
atol=1e-6. All model parameters are frozen for the additional evaluation; full
parameter hashes and frozen-prefix hashes must remain unchanged. Record actual
input hashes, indices, checkpoint identities, per-block losses and paired seed
deltas. Do not choose checkpoints or tune parameters from these outcomes.

The hypothesis is that PPR diffusion improves selection over direct semantic
top-k when training and inference gates are held equal. Compare both selectors
under the 128-local + 2x32-remote attention budget, with wider 192-token SWA as a
budget control. Three data-order seeds are paired, not independent extra corpus
samples. This experiment does not yet test long-context retrieval beyond K*W.

Any failed source/asset/plan hash, control reproduction, reload reproduction,
frozen-prefix/parameter invariance or required case coverage check prevents a
successful report and preserves diagnostic evidence. No tolerance relaxation.

Local artifacts: `artifacts/ungated-selector-control-20261105-r1`.
Cluster: MOHESR A100 MIG, existing environment, one sequential pipeline job.
