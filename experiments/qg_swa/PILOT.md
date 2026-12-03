# Bibalex execution pilot

Slurm job `365605` completed on 24 November 2026 in 5 minutes 34 seconds on one Tesla K80. All eight sanity tests passed on the cluster. The job used PyTorch 2.0.1+cu117 and Transformers 4.40.2, Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987`, and seed 1729. The previous attempt, job `365604`, stopped at test collection because Transformers 4.51.3 required `torch.compiler` in that environment.

The pilot ran two updates per trained arm on 4,096-token sequences, with one frozen-backbone update and one hard-stage query/output update. It used one development example and one test example per task. The text result scores 64 next-token predictions at stride 64, and passkey exact match scores a single four-digit answer.

| Arm | Eligible groups opened | Sampled text perplexity | Passkeys correct | KV block reads | KV block reads skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base pure SWA | 0% | 150.89 | 0/1 | 0 | 669,696 |
| Trained unconditional top-k | 100% | 113.36 | 0/1 | 669,696 | 0 |
| Pre-RoPE, target 20% | 23.16% | 137.04 | 0/1 | 154,970 | 514,726 |
| Matched random, target 20% | 23.16% | 136.89 | 0/1 | 155,105 | 514,591 |
| Pre-RoPE, target 10% | 11.43% | 139.36 | 0/1 | 76,473 | 593,223 |
| Matched random, target 10% | 11.43% | 140.54 | 0/1 | 76,532 | 593,164 |
| Post-RoPE, target 20% | 22.56% | 137.53 | 0/1 | 150,788 | 518,908 |
| Matched random, post-RoPE checkpoint | 22.56% | 139.86 | 0/1 | 151,111 | 518,585 |

The learned and random masks had equal open counts for every sequence, layer and KV group. Their block-read totals differ because early eligible positions have only one block available. Executed reads transferred raw K/V from host storage. The base SWA arm recorded zero host reads.

| Learned arm | Text opened | Query opened | Answer opened | Selected needle at answer positions |
| --- | ---: | ---: | ---: | ---: |
| Pre-RoPE, target 20% | 23.14% | 30.49% | 45.31% | 3/192 |
| Pre-RoPE, target 10% | 11.41% | 19.70% | 33.33% | 1/192 |
| Post-RoPE, target 20% | 22.54% | 28.98% | 40.10% | 3/192 |

All gated arms stayed below 25% eligible usage. The one-query sample provides little recall evidence, and all arms missed the passkey. The separately trained unconditional reader selected the needle on only 1 of 192 layer-group decisions at answer positions, indicating a weak routing baseline in this pilot. Each gated arm exceeded the unconditional perplexity margin, and the 20% pre-RoPE arm also had slightly higher sampled perplexity than its matched random control. The pilot failed the joint criterion.

All gated arms showed nonzero gate and router gradients on the soft recall update. Their first hard-stage text update showed zero router gradient, consistent with the hard gate starving the router of text-task signal early in this schedule. Evaluation thresholds were calibrated separately on development examples.

The remote release and evidence live in `~/data/qg-swa-20261124-pilot-r2`. Local copies of the full metrics, per-layer diagnostics, calibration thresholds and Slurm logs are under `runs/bibalex-pilot-365605/`.

| Archive | SHA-256 |
| --- | --- |
| Remote source release | `168d19af65ae4f7a7ec7dad19d761bc1c093bb9ddb61b9cbc8022b3a8c623192` |
| Downloaded pilot evidence | `1ee0239197ad26f59325ca6386d797fa76560ae931b9c4988db0c079cb89f9ff` |
