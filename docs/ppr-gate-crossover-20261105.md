# Saved-checkpoint gate crossover, 5 November 2026

User-authorized evaluation-only follow-up to the T-PPR pilot. Use the existing
A100/Triton pilot at `temporal-ppr-block-routing-20261104-r2` without changing
its files, checkpoints, model/token assets, environment or frozen-prefix tensors.
MOHESR is available while Bibalex is occupied by unrelated experiments.

Five gated methods x three data-order seeds = 15 checkpoints: direct semantic
top-k, structural PPR K8, semantic-weighted PPR K4, semantic-weighted PPR K8,
and semantic-weighted PPR K8 with raw log-probability gates. Include the three
already-ungated PPR checkpoints as paired repeatability controls (18 checkpoints
total). Each is evaluated twice: original gate configuration, then `gate=none`.
No optimizer, gradient step or parameter update is performed.

All scored inputs are the same four validation and eight test blocks of 512
tokens used in the original pilot. First reproduce each checkpoint's saved
per-block scores, with fixed absolute CE tolerance 1e-6, before evaluating the
disabled-bias condition. Require bitwise-identical per-block CE in the ungated
repeatability controls. Adapter tensor names, shapes, dtypes and finiteness must
match the original attention-only parameter set exactly; freeze all parameters
after loading. Hash every parameter before and after the intervention and check
the canonical prefix independently. Pin original source, plan, report, assets,
prefix, per-case evidence and adapter hashes before execution.

The original router configuration and all weights remain fixed apart from the
attention log-gate policy. Routing is recomputed normally: removing a bias can
change hidden states and later layers' routes. This experiment measures the
end-to-end inference intervention, not a comparison with routes held identical.

Report original and disabled CE on both splits for each seed and method, their
paired deltas, wins/ties and means. Negative disabled-minus-original CE means
removing the bias helps. Separately compare the gated-trained PPR K8 checkpoint
with its evaluation bias disabled against the already-ungated-trained PPR K8
control. This separates evaluation-policy effects from differences in training
regime, without proving the mechanism of either effect.

These are previously inspected held-out blocks and the same three data-order
seeds; the result is a diagnostic and does not establish fresh generalization,
long-context retrieval, or that PPR outperforms an ungated-trained semantic
selector. No test-driven hyperparameter selection or tolerance relaxation.
Any failed reproduction, hash, invariance or repeatability check stops the job,
preserves the evidence and prevents a successful report.

Code: `hpc/evaluate_ppr_gate_crossover.py`, `hpc/deploy_ppr_gate_crossover.py`.
Local artifacts: `artifacts/temporal-ppr-gate-crossover-20261105-r1`.
