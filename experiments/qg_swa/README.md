# Query-Gated Hierarchical Sliding-Window Attention

This directory is a standalone Qwen2 uptraining and evaluation project. Copy it as a unit to run it from another checkout or a Bibalex release. The Python package uses PyTorch, Transformers and NumPy. Model weights and tokenized data are supplied separately.

The [Bibalex pilot report](PILOT.md) records the first end-to-end run and its limits. Subsequent experiments are tracked in the [research log](ITERATIONS.md).

## Design

Each attention layer pools the unrotated query heads in a KV group and computes one gate logit for that token and group. An attention query is eligible for retrieval only after at least one complete block has left the causal window. At evaluation, the gate compares its logit with a fixed threshold calibrated on development data. Closed groups perform sliding-window attention and dispatch no block search or KV fetch.

Each block is indexed by coordinate-wise minima and maxima of its unrotated keys. A sign-aware dot product gives an upper bound for the best possible key match in the block, so an isolated high match can influence the descriptor. The envelope can overestimate similarity when its extrema occur on different tokens. A learned per-group rescaling changes the routing direction, and selected routing scores also bias remote attention so the task loss can update the router despite discrete top-k selection.

Fetched keys are rotated at their original positions. Remote attention normalizes over the selected tokens and is blended into the local result with a learned per-group coefficient. The coefficient starts near 0.12 to preserve the pretrained local path early in training. The post-RoPE ablation changes the router's input space while keeping original-position RoPE for the attention read in both arms.

Training alternates untouched text and synthetic passkey contexts. It first freezes the backbone and updates the gate, router and blend. It then updates the pretrained query and output projections at a lower learning rate. The gated arms start with soft blends and anneal temperature, route execution and blend strength toward hard decisions. A differentiable per-group budget penalty controls usage. Positive gate and block-routing losses on the synthetic query span supply a signal for long-range access. Those positions also continue to exercise the reader during training when the hard gate would close.

## Run

From this directory, install the package in a Python environment and run the sanity tests.

```sh
python -m pip install -e '.[test]'
python -m pytest -q
```

Pass disjoint sets of pretokenized Qwen streams. Each file is either a one-dimensional integer `.npy` array or raw little-endian int64 `.bin`. Each development and test split needs two nonoverlapping windows per requested case count, one for text and one for passkey evaluation. Passkey values are also partitioned by split. The default protocol uses a 4,096-token sequence, 512-token window, 64-token blocks and two reads per open group where available.

Use `python -m qg_swa.prepare --model <snapshot> --input <documents> --output <new-directory>` to tokenize local UTF-8 files and save a provenance manifest.

```sh
python -m qg_swa.study \
  --train /data/train.bin \
  --dev /data/dev-*.npy \
  --test /data/test-*.npy \
  --output runs/seed-1729
```

The default checkpoint is Qwen2.5-0.5B at revision `060db6499f32faf8b98477b0a26969ef7d8b9987`. Use `--model` for a local snapshot. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B)

For Bibalex, submit from the uploaded experiment directory and set `VIRTUALSINK_ENV` to an environment with CUDA support for the allocated GPU. Use Transformers 4.40.2 with legacy K80 PyTorch. If those dependencies are installed in a separate library directory, set `QG_SWA_DEPENDENCIES` to that directory. The batch launcher sources the bundled Bibalex runtime and runs the tests before training.

```sh
mkdir -p logs
VIRTUALSINK_ENV=/path/to/k80/environment sbatch \
  --output=logs/%x-%j.out --error=logs/%x-%j.err \
  hpc/run.sh --model /models/Qwen2.5-0.5B \
  --train /data/train.bin --dev /data/dev-*.npy --test /data/test-*.npy \
  --output runs/seed-1729
```

Use a separate output directory for each seed. Rerunning with the same arguments resumes training from the last saved update and reruns evaluation. `--arms` limits the run to named arms. `--ppl-stride` above one scores a regular subsample and is intended for smoke runs.

Use `--development-eval` in place of `--test` for exploratory adaptation. The runner uses distinct text files and passkey pools for training, calibration and development evaluation. The development-only reader probe is available as `python -m qg_swa.probe` or as `hpc/run.sh probe` under Slurm.

The default training options preserve the execution pilot. Explicit options enable partition-weighted joint attention with `--fusion joint`, original or contiguous retrieved positions with `--retrieval-positions`, and training-only interventions. `--teacher-block-warmup` inserts the labeled block into the selected set during recall warmup. `--train-gate-calibrate-every` refreshes training thresholds on separate training contexts, `--train-gate-explore` reserves a probability of training-only reads, and `--train-near-controls` includes prompts whose evidence is already local. Held-out learned, random and unconditional arms make their own routing decisions under the same reader architecture.

`--frozen-reader-checkpoint` copies a trusted, completed development-only unconditional checkpoint into the pre-RoPE gated arms and trains only their gate parameters. The donor must match the model, routing layout and training inputs. This experiment compares gate policies on identical reader weights.

`--gate-utility-teacher` adds training-only gate labels for the frozen reader. It differentiates sampled language and answer loss with respect to each open read's contribution, then labels the most beneficial eligible reads up to the target budget. At evaluation, the learned gate uses its query features and calibrated threshold.

Use `--continue-training-from` with a completed checkpoint, a higher `--steps` count and a fresh output directory to extend a single arm. The runner validates the original settings and resumes its optimizer, step index and training threshold.

`--descriptor representatives` stores one normalized key from each of up to four segments, chosen by distance from its segment mean. It scores the maximum cosine affinity across representatives. `--routing-query head_max` scores each query head and takes the maximum within its KV group. It preserves one gate and one top-k selection per KV group and adds scoring work per block when the gate opens.

## Comparisons and interpretation

The full run evaluates base-model pure SWA, a separately uptrained unconditional top-k reader, gated pre-RoPE arms at 20% and 10% target usage, and a gated post-RoPE arm at 20%. Each gated checkpoint also runs in unconditional, pure-window and matched random modes. The random control uniformly samples the learned count of openings for each layer, sequence and KV group from eligible positions. This is an offline matched control with exactly equal aggregate opening counts. The number of block scores can differ with token position because more blocks are eligible later in the sequence.

`summary.json` records perplexity, passkey exact match and the point-estimate criteria. Per-arm `evaluation.json` retains per-case results and per-layer counts by token type, including how often selected blocks contain the needle. Passkey exact match requires the full-vocabulary argmax to be correct for all four answer tokens given the gold prefix. By causality, this event also implies that greedy generation would produce all four tokens correctly. Text perplexity includes every next-token prediction when the evaluation stride is one.

The point-estimate criterion requires at most 25% of eligible gates to open, recall within five percentage points of the separately uptrained unconditional reader and text NLL within 0.02 nats per token. It also requires strictly better recall and lower text NLL than the exactly rate-matched random control. Inspect pure SWA and unconditional quality before attributing a gap to gating. Low unconditional needle hit rates indicate difficulty with block routing. High hit rates with poor recall indicate that routing found the relevant block but the attention read and decoder did not recover the answer. Repeat across training seeds and account for case-level variation before drawing research conclusions.

On CUDA, evaluation copies the raw history bank to host memory and counts byte transfers for the selected K/V reads. `--device-kv` selects an on-device bank. The implementation evaluates batched causal sequences and exposes read counts for closed and open rows. Its transfers and wall times represent the batched implementation. A production streaming cache and token-by-token latency measurements are outside this implementation.
