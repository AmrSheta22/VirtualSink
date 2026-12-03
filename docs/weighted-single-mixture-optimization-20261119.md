# Weighted single-slot optimization study

Frozen before launching on 19 November 2026. Pythia410M FP32; one virtual KV slot. Every run starts from the exact saved attention-weighted four-slot collapse from the 18 November study (SHA256 `6c1245efb208035855a8d7d7789b4295bc3757872daf861099ff28d34c91befb`). This study does not isolate the causal benefit of weighting.

Each run consumes 16,777,216 input tokens: 4,096 optimizer updates, two 2,048-token microbatches per update, full-block next-token CE, AdamW without weight decay, global gradient clipping at 1, 100-update warmup and cosine decay to zero. There are two paired seeds, 1729 and 1730. The archived mixture has 2,731 book, 2,731 web and 2,730 scientific blocks. Within each seed, all candidates consume exactly the same blocks in the same order. The model backbone stays frozen. Endpoint selection is always update 4,096; periodic validation does not select checkpoints.

Twenty runs compare direct KV optimization and a training-only residual generator, each at five peak K/V learning-rate pairs:

| Name | K | V |
|---|---:|---:|
| base | 1e-4 | 1e-3 |
| k-low | 3e-5 | 1e-3 |
| k-high | 3e-4 | 1e-3 |
| v-low | 1e-4 | 3e-4 |
| v-high | 1e-4 | 3e-3 |

This is a small coordinate search, not an exhaustive joint search. Learning-rate sensitivity motivates tuning adaptation methods separately ([LoRA, Appendix D–E](https://arxiv.org/html/2106.09685v2)).

For each layer, the generator has independent K/V networks, shared across heads within that layer: fixed seed-dependent 32-dimensional head latents, Linear(32,128), tanh, Linear(128,64). The last weight and bias are zero. Its output is added to the frozen existing K/V tensors, so initialization is identical. This residual fixed-latent variant is inspired by the training parametrization in [Prefix-Tuning §4.3](https://aclanthology.org/2021.acl-long.353.pdf), rather than an exact reproduction. Direct optimization trains 49,152 parameters; the generator trains 599,040 (12.1875 times as many), plus fixed latent and initial-KV buffers. Both export only 49,152 raw KV parameters. The MLP is discarded for inference. Report peak GPU memory, elapsed training time, allocated GPU-hours, gradient norms/clipping and effective KV update norms separately.

Development uses the existing twelve documents (four per domain). Independently for each method, select the rate minimizing mean document CE within each domain, then equal-weight the three domain means and the two seeds. Ties within 1e-6 CE prefer the base rate, then declared rate order. Numerical divergence remains an outcome: no reseeding or rate rescue. A candidate must complete both seeds to be eligible; both base controls must complete. Execution failures block selection until recovered with the original identity and budget.

Fresh confirmation uses eighteen length-selected documents: six PG19 books at 8,192 predictions and six each web/science at 2,040. Exclude previous evaluation identities and pinned training text identities and near-overlaps (at least 256 shared normalized word 5-grams and 30% shorter-document containment). Source inventory, raw texts and token hashes are recorded before training. No losses are used to select documents. This does not establish absence from model pretraining. Selection is sealed before any confirmation scoring. Evaluate natural four-token sinks, the frozen weighted single slot, both default-rate seeds and both selected-rate seeds for each method (deduplicated: six to ten policies).

The primary confirmation contrast is selected MLP minus selected direct, equal-weighted across domains. Also report each method's selected-minus-base contrast, natural/frozen controls, each domain, and startup/transition/post-eviction regions. Report paired document/seed bootstrap 95% and 97.5% intervals with 20,000 resamples; two seeds limit precision. These intervals are descriptive, without a familywise significance claim across secondary contrasts. A practical improvement requires at least 0.5% balanced PPL reduction, a 97.5% interval below zero, the same direction in both seeds, and no book-domain regression above 0.5%. Publish null and negative outcomes. Per-token outputs and an independent final integrity audit are required.

Use official combined-attention arithmetic with the existing cache size and positions, materialized KV only. Before training, test zero initialization, checkpointed backpropagation, finite full-length updates, frozen backbone, exported-logit equality and the official cached oracle. Qualify every final checkpoint using the same oracle. Save optimizer, scheduler, generator, effective KV, RNG and data identity every 64 steps; preserve rollback evidence and failed evaluation attempts.

Maximum concurrency is five two-GPU training nodes, each running two independent single-GPU workers; evaluation uses at most two paired nodes. Caps: gate 4 GPU-hours, training 400 GPU-hours, development 48 GPU-hours, confirmation 24 GPU-hours; CPU preparation 4 hours. Time limits bound initial training allocations to 400 GPU-hours. Recovery must deduct already allocated time and cannot reset caps. Evaluation ledgers count both allocated GPUs, including temporarily idle paired workers. Expected training is roughly 13–15 hours per run, two waves; final results are estimated at 36–48 hours after GPU admission, subject to measured throughput and queueing. After each submission, report an ETA and inspect logs at least twenty seconds later. No automatic budget expansion.
