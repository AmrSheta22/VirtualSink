# QG-SWA research log

Use development examples to choose changes and report those results as development evidence. Preserve each submitted release, its settings, and the stdout, stderr and metrics. Training, threshold calibration, development evaluation and confirmation use disjoint text inputs. Confirmation uses a fresh passkey key pool and a fixed protocol after development choices are locked. The single-example execution pilot remains exploratory.

## Confirmation criteria

Run at least two independent training seeds. Use at least 48 disjoint long-text cases and 48 disjoint passkey cases, with uncertainty calculated from paired cases and reported by seed. Score all next-token predictions on the long-text cases. The separately uptrained unconditional reader must reach at least 25% exact recall and exceed base SWA, so parity at zero accuracy cannot qualify. Each QG-SWA candidate must meet the following criteria together.

- At most 25% of eligible layer-group decisions open, with measured skipped block scores and KV reads.
- Accuracy is within five percentage points of unconditional top-k and text NLL is within 0.02 nats per token.
- Recall is strictly higher and text NLL strictly lower than the within-sequence, within-layer, within-KV-group rate-matched random control.

Run the 10% and 20% pre-RoPE arms and a 20% post-RoPE routing ablation. Report both the separately uptrained unconditional reference and the unconditional mode on the gated checkpoints. Oracle intervention is a reader and data diagnostic whose results are excluded from these criteria.

## 24 November 2026

### Execution pilot

Job `365605` verified the pipeline. It also showed weak unconditional routing and zero router gradient on the first hard-stage text step. [Execution pilot](PILOT.md)

### Development reader and router probe

Job `365613` uses the same pretrained snapshot with frozen weights. It runs eight paired 4,096-token development contexts with independently chosen passkeys. Within each case, the near, distant and absent variants reuse the background, prompt and answer. The target-block intervention opens only at the same annotated query positions as its query-only top-k control, forces the gold block into the same retrieval budget, and keeps all blocks causally evicted. It compares the existing fixed blend with partition-weighted joint attention and tests contiguous re-indexed RoPE positions for the joint reader.

Use near and absent controls to qualify the prompt. Compare matched query-only top-k and oracle reads to identify routing loss, then compare oracle readers to identify fusion and RoPE effects. If an oracle improves only token NLL, preserve exact match as the primary recall measure and use the NLL delta as a development signal. If a routing option has no detectable gold-block advantage, inspect representation quality before committing more training compute.

The frozen release is `~/data/qg-swa-20261124-diagnose-r1`, archive SHA-256 `3345106c846e10add041621409b0a31bb7ddb864ffa429bbe20cc044c82b23b3`. The launcher arguments after the script were `probe --model <pinned-snapshot> --dev <prepared-data>/dev-*.npy --output <release-root>/results --cases 8`. The probe accepts development paths only.

The job completed in 3 minutes 42 seconds. All 11 release tests passed on the allocated K80. The archived per-case output is under `runs/bibalex-probe-365613/`.

| Condition | Exact passkeys | Answer NLL | Gold-block hits at answer positions |
| --- | ---: | ---: | ---: |
| Near pure SWA | 8/8 | 0.459 | — |
| Missing pure SWA | 0/8 | 3.393 | — |
| Distant pure SWA | 0/8 | 3.388 | — |
| Unconditional fixed blend | 0/8 | 3.632 | 91/1,536 |
| Query-only top-k, fixed blend | 0/8 | 3.413 | 79/1,536 |
| Query-only oracle, fixed blend | 0/8 | 3.267 | 1,536/1,536 |
| Query-only top-k, joint attention | 0/8 | 2.628 | 62/1,536 |
| Query-only oracle, joint attention | 0/8 | 2.581 | 1,536/1,536 |
| Query-only oracle, joint attention with rebasing | 0/8 | 2.626 | 1,536/1,536 |

The near control qualified the task for the frozen model. Weak top-k hits and weak accuracy despite exact gold-block delivery establish two distinct failure modes on this sample. Joint attention with original positions produced the lowest answer NLL under oracle retrieval and is the reader selected for the next training trial. The change has yet to yield exact distant recall.

### Block descriptor and query pooling probes

Job `365615` repeated the same eight development backgrounds, keys and query positions. With joint attention and the same top-k size, the segment representatives returned the gold block on 88 of 1,536 answer-group decisions, compared with 62 for the envelope. Answer NLL was 2.686 with representatives and 2.628 with the envelope. Both arms recovered 0/8 distant passkeys. Better block hit coverage did not improve answer quality in this frozen run.

The source release was `~/data/qg-swa-20261124-descriptors-r1`, archive SHA-256 `d1d5277200b86730f88472fd058fa58325779259e8780eb83a66645109f0ff6a`. Raw results are under `runs/bibalex-descriptors-365615/`. Job `365617` runs the same paired probe with both descriptors and both group-mean and per-head-maximum query scores. It was staged from `~/data/qg-swa-20261124-head-reduction-r1`, archive SHA-256 `b582a791caa41e757b74249aeb7c5ea822815b1245fa7b1dd9b4a6f3a1d57e10`.

Job `365617` passed all 14 release tests and completed in 1 minute 38 seconds. Both mean-query results replicated on the same cases. The per-head maximum failed to improve answer NLL over the original envelope with mean queries. The representatives with mean queries still gave the most gold-block hits. All four conditions scored 0/8 exact. Raw results are under `runs/bibalex-head-reduction-365617/`.

| Descriptor | Query reduction | Answer NLL | Gold-block hits at answer positions |
| --- | --- | ---: | ---: |
| Envelope | Mean | 2.628 | 62/1,536 |
| Representatives | Mean | 2.686 | 88/1,536 |
| Envelope | Per-head maximum | 2.669 | 68/1,536 |
| Representatives | Per-head maximum | 2.650 | 59/1,536 |

### Joint-attention uptraining on development data

The first launch, `365614`, passed its 12 tests and stopped before model training because some prepared development arrays contained only 2,049 tokens. Their original development documents were retokenized without truncation from the same checkpoint. The input and output hashes are in `~/data/qg-swa-20261124-devtokens-r1/manifest.json`, SHA-256 `689ef9fc133e66c3156a0a65349ac5ca67baf6158bed9c3972dabdf0937ef2c8`.

Retry `365616` uses the identical source release and separate development documents for threshold calibration and evaluation. It compares base pure SWA, a trained unconditional top-k arm, and a 20% gated arm with exact rate matching. The two trained arms share original-position joint attention, 24 matched updates, six warmup steps with labeled-block insertion on recall contexts, and an eight-step hardening ramp. The gated arm refreshes thresholds on training contexts every six steps after warmup and uses 5% training-only exploration. Development evaluation uses learned routing, four text cases with stride 16, and four passkey cases.

The source release is `~/data/qg-swa-20261124-joint-curriculum-r1`, archive SHA-256 `05044d60992096709e9631b183705c793ac5930fae34a3a72e7b8acf0db01f5f`. The study options were `--arms pure always pre20 --fusion joint --steps 24 --warmup 6 --anneal 8 --train-tokens 64 --answer-weight 3 --save-every 8 --calibration-cases 2 --test-cases 4 --ppl-stride 16 --teacher-block-warmup --train-gate-calibrate-every 6 --train-gate-explore 0.05`. The active output is `results-r2` under that release root.

Job `365618` uses the head-reduction release with `--arms always pre20 --descriptor representatives` and the same remaining study options, splits, mean-query scoring and seed as `365616`. It tests whether better gold-block coverage translates into recall after the same reader curriculum. The pure SWA result from `365616` is its paired baseline. Its output directory is `results-train-representatives` under `~/data/qg-swa-20261124-head-reduction-r1`.

Both jobs completed with exit code zero. The envelope run took 21 minutes 14 seconds and the representative-key run took 20 minutes 51 seconds. The paired development sample contains four passkeys and 1,024 scored text predictions per condition at stride 16.

| Descriptor and mode | Exact passkeys | Answer NLL | Sampled text PPL | Eligible groups opened |
| --- | ---: | ---: | ---: | ---: |
| Base SWA | 0/4 | 3.749 | 65.99 | 0% |
| Envelope, trained unconditional | 3/4 | 0.754 | 17.84 | 100% |
| Envelope, learned gate | 0/4 | 2.323 | 31.01 | 21.31% |
| Envelope, matched random | 0/4 | 2.446 | 29.38 | 21.31% |
| Envelope, gated checkpoint in unconditional mode | 1/4 | 1.739 | 17.58 | 100% |
| Representatives, trained unconditional | 1/4 | 1.746 | 18.95 | 100% |
| Representatives, learned gate | 0/4 | 2.463 | 33.78 | 21.42% |
| Representatives, matched random | 0/4 | 2.444 | 31.01 | 21.42% |
| Representatives, gated checkpoint in unconditional mode | 1/4 | 1.810 | 18.91 | 100% |

The gated envelope found the gold block 140 times at answer positions versus 34 for its matched random control. It still missed all four complete answers, and its text PPL exceeded the matched random control. Opening every gate on this checkpoint recovered one answer, while the separately trained unconditional reader recovered three. This suggests testing the gate on the stronger reader without changing the reader weights. The representative-key checkpoint had 275 unconditional hits versus 246 for the envelope, with lower exact recall.

Full evidence is in `runs/bibalex-joint-365616/` and `runs/bibalex-joint-365618/`. Archive SHA-256 values are `983192fded459bd37c1f74cae0d5f1f4810ef7bb00925fa22219d9daf1f01625` and `cd1c23573e455f13cd7d122b167f0d27495535c168b77c03d2a9fdc03268b915`.

### Frozen unconditional reader with trained gates

Initialize both pre-RoPE budget arms from the completed unconditional envelope checkpoint from job `365616`, keep its query/output projections, router and reader blend frozen, and train only new gate parameters. The gate-only run uses seed 1730 and the same development calibration and evaluation contexts. Every policy has access to the same weights and selected blocks are determined by learned ranking throughout. The 100%-open mode should reproduce the donor metrics on the paired cases, which is a transfer fidelity check. Pure SWA, the two fixed-rate controls and actual reads remain reported. This development comparison tests whether gating can retain the competent reader's recall at 10% and 20% target usage.

Job `365704` uses `~/data/qg-swa-20261124-frozen-reader-r1`, archive SHA-256 `5cddb21e56e28e4d85e95d02277812584d93ae8d82586a98fd83adc297e34659`. The donor is `~/data/qg-swa-20261124-joint-curriculum-r1/results-r2/always/checkpoint.pt`, SHA-256 `579bc96df882ad946ac231fa1378431627d8acdca1560d78c59a19e128254d2b`. The study uses the same development data paths as job `365616` with `--arms pre20 pre10 --fusion joint --frozen-reader-checkpoint <donor> --seed 1730 --steps 16 --warmup 2 --anneal 6 --train-tokens 64 --answer-weight 3 --save-every 8 --calibration-cases 2 --test-cases 4 --ppl-stride 16 --train-gate-calibrate-every 6 --train-gate-explore 0.05`. The output is `results` under the release root.

All 15 tests passed on the allocated K80. The first update recorded a nonzero gate-weight gradient and zero router gradient, consistent with the frozen-reader design. Job `365704` completed in 17 minutes 3 seconds. Both always-open modes exactly reproduced the donor's passkey count, answer NLL and sampled text NLL.

| Mode | Exact passkeys | Answer NLL | Sampled text PPL | Eligible groups opened | Executed KV block reads |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen donor, always open | 3/4 | 0.754 | 17.84 | 100% | 2,678,784 |
| Frozen donor, pure SWA mode | 0/4 | 3.306 | 56.47 | 0% | 0 |
| Target 20%, learned | 0/4 | 2.880 | 47.52 | 26.02% | 697,678 |
| Target 20%, matched random | 0/4 | 3.478 | 44.22 | 26.02% | 696,891 |
| Target 10%, learned | 0/4 | 3.291 | 49.46 | 11.97% | 320,241 |
| Target 10%, matched random | 0/4 | 3.738 | 47.92 | 11.97% | 320,661 |

Both learned gates selected more gold blocks and improved answer NLL over their random controls. Both tied on exact recall and worsened text perplexity. The 20% arm also exceeded the 25% open-rate ceiling. Side-by-side weights and cases isolate this shortfall to gate policy and its effect on the hidden-state trajectory. Full evidence is under `runs/bibalex-frozen-365704/`, archive SHA-256 `1f24f4976d51ac3a071ff866d306a5ed3b82b2fdd80ae3a54bb44f5d043fa9d0`.

### Gate supervision from read utility

Keep the donor, 20% target, training steps, case order, seed and matched controls from job `365704`. The intervention adds a loss on gate logits using the frozen reader's gradient with respect to each individual read's blend strength at the fully open operating point. The teacher targets the positive marginal gains with largest magnitude up to the group budget. It uses the same sampled training loss and labels. This is a first-order estimate on an unconditional hidden-state trajectory, so it may diverge from actual utility after many gates close. Calibration and evaluation use the existing inference path. The sealed confirmation split stays unused.

Job `366477` runs from `~/data/qg-swa-20261124-gate-utility-r1`, archive SHA-256 `7011e8f6c7072a819b8f2330086b5f9fdcf7d7713e02c7d81ce4ed0d1dbb3f4f`. It reuses the parent donor and data arguments and passes `--arms pre20 --fusion joint --frozen-reader-checkpoint <donor> --gate-utility-teacher --seed 1730 --steps 16 --warmup 2 --anneal 6 --train-tokens 64 --answer-weight 3 --save-every 8 --calibration-cases 2 --test-cases 4 --ppl-stride 16 --train-gate-calibrate-every 6 --train-gate-explore 0.05`. The output is `results` under the release root. The two added tests verify the utility target's sign, eligibility and budget, and verify that backpropagating into read strengths leaves the gate parameters without gradients.

All 17 release tests passed on Bibalex. The first 4,096-token optimizer update was finite, with positive-utility labels on 19.20% of eligible decisions, a nonzero gate gradient and zero router gradient. Job `366477` completed with exit code zero in 16 minutes 26 seconds on 24 November 2026 at 21:19 Cairo time.

| Mode | Exact passkeys | Answer NLL | Sampled text PPL | Eligible groups opened | Executed KV block reads |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen donor, always open | 3/4 | 0.754 | 17.84 | 100% | 2,678,784 |
| Frozen donor, pure SWA mode | 0/4 | 3.306 | 56.47 | 0% | 0 |
| Read-utility teacher, learned gate | 0/4 | 3.020 | 47.35 | 25.86% | 693,101 |
| Read-utility teacher, matched random | 0/4 | 3.488 | 42.25 | 25.86% | 692,697 |

The learned gate found the gold block 70 times at answer positions against 46 for matched random. The exact recall tie, higher text perplexity and open rate above 25% leave the joint criterion unmet. Relative to the earlier trained 20% gate on the same donor and cases, read-utility supervision changed sampled text NLL from 3.8612 to 3.8575 and answer NLL from 2.8805 to 3.0196. It widened the text NLL gap to the matched random control from 0.0720 to 0.1139. The unconditional results reproduced the donor exactly. Full evidence is under `runs/bibalex-gate-utility-366477/`, archive SHA-256 `df984136f69e78c15af4d22e400024fe6134e0022f5926eef8c43b815c324279`.

## 27 November 2026

Bibalex job `368636` audited all three frozen-reader gate checkpoints and replayed the archived development cases with the exact saved thresholds. All 120 serialized non-gate tensors, covering 38,559,792 entries per checkpoint, were bitwise equal to the donor. The final utility and baseline 20% gate-weight vectors had cosine similarity 0.955 and a relative L2 difference of 29.7%.

| Gate | Calibration cases, SWA states | Development cases, SWA states | Development cases, gated states |
| --- | ---: | ---: | ---: |
| Baseline 10% | 9.99% | 10.50% | 11.97% |
| Baseline 20% | 19.92% | 19.41% | 26.02% |
| Utility 20% | 19.91% | 19.56% | 25.86% |

Replay matched every archived aggregate layer-by-case opening count. On the utility checkpoint, allowing earlier layers to retrieve flipped 13.56% of eligible decisions and raised the net opening rate by 6.30 percentage points on the same cases. The data split shift on SWA states was −0.35 percentage points. Layer rates ranged from 17.58% to 47.03%, averaging over both KV groups.

In the utility run, median global gate-gradient norm before clipping was 5.09 on passkey updates and 0.364 on plain-text updates. Each of eight passkey steps and one of eight text steps exceeded the 1.0 clip threshold, the same counts as the matched 20% baseline. The two 16-step norm traces had Pearson correlation 0.91. The available training trajectory consists of global norms for each step and per-weight maxima at steps 1 and 3.

The utility gate opened on 283 of 768 answer-position decisions, versus 187 for matched random. Gold hits per answer opening were 70/283 (24.73%) and 46/187 (24.60%). In this sample the extra gold reads came largely from opening more often around the answer. Both gates recovered 0/4 passkeys. This audit supports a calibration mismatch between SWA and gated hidden states and shows persistent differences in gradient magnitude by example type. The cause of the quality shortfall remains open.

Raw replay output, diagnostics, scripts and logs are under `runs/gate-inspection-20261127/`. The replay output SHA-256 is `e3441bfa0efe7d80da69bebdea262abf97aa8e4c10dc68a034f2c115d6d61550`.

### Training-length comparison

Continue the 20% utility gate from its completed 16-update checkpoint to 32 and then 64 updates. Restore optimizer moments, the last training threshold and the step index used to seed data selection and exploration. Keep the reader, objective, teacher, training hyperparameters, calibration procedure and development cases fixed. Preserve separate results and checkpoints at 16, 32 and 64 updates. Use each checkpoint's exactly rate-matched random control to interpret its quality and record changes in actual usage separately. The sealed confirmation data remains unused.

Bibalex job `368637` uses `~/data/qg-swa-20261127-gate-extension-r1`, source archive SHA-256 `b6d870c12823be8237cce029073598e9a6bd7a188837f85ba871201ca4d63a7f` and launcher SHA-256 `d3718ad2523f4e778f7f68073d64cb54ee6c8e4c49e10a512784c0d1e5b35935`. The 16-step starting checkpoint SHA-256 is `fa8c88bc57f45463d26496b59e879f38c52d37322d718c5f5026a5c6267bd4eb`. The launcher is saved locally under `runs/gate-extension-20261127/` and retains the full run arguments. The outputs are `step32` and `step64` under the remote release root. Local tests verify bitwise agreement between a resumed and uninterrupted small-model run.

All 18 tests passed locally and on Bibalex. The K80 run restored the 16-step checkpoint and completed optimizer update 17 with finite loss and gradients. Job `368637` completed both development evaluations with exit code zero at 10:32:57 Cairo time on 27 November 2026 after 38 minutes 19 seconds.

| Updates | Learned / random exact passkeys | Learned / random answer NLL | Learned / random sampled text PPL | Eligible groups opened | Learned KV blocks read |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 | 0/4 / 0/4 | 3.020 / 3.488 | 47.35 / 42.25 | 25.86% | 693,101 |
| 32 | 0/4 / 0/4 | 2.375 / 3.939 | 47.65 / 46.66 | 30.42% | 815,692 |
| 64 | 1/4 / 0/4 | 1.615 / 3.604 | 50.06 / 45.78 | 28.16% | 754,549 |

The continued run preserved the original training history through step 16 and the stage-one history through step 32. The 64-step job recorded the 32-step checkpoint SHA-256 `ac5cf060e7cde11bfbba109420cf862f8faf564b362efda3981c3abaa9c42443`.

Answer NLL improved at each checkpoint. The 64-step gate recovered one distant passkey and its matched random control recovered zero. The gate used fewer reads at 64 updates than at 32 updates, and more than at 16 updates. Opening rates therefore vary across the training-length comparison. All three checkpoints exceeded the 25% opening ceiling and had higher sampled text perplexity than matched random. The always-open donor stayed at 3/4 and 17.84 PPL in all three evaluations. This result supports further investigation of passkey quality on development data. The joint criterion remains unmet.

The continuation evidence is under `runs/gate-extension-20261127/`, archive SHA-256 `9f5028fcd3148acae660e34e15ea56f7dc859c149bbb1a54aa2fa0e67f906e02`.

### Continuation through 128 updates

Bibalex job `384034` continues from the completed 64-update utility checkpoint and evaluates after 96 and 128 updates. It uses the same source archive as job `368637`, the same frozen reader and optimizer settings, and the same development calibration and evaluation cases. Each evaluation includes the exactly rate-matched random control. The launch changes the continuation parent, update endpoints and Slurm wall limit.

The remote release is `~/data/qg-swa-20261127-gate-extension-128-r1`. Its source archive SHA-256 is `b6d870c12823be8237cce029073598e9a6bd7a188837f85ba871201ca4d63a7f`, the launcher SHA-256 is `dc9b64795b8169b45348e122ff62c6f75901c293e70de1005a7afc6adddf4332`, and the 64-update parent checkpoint SHA-256 is `70b159755904f3473b459a9f966b65faaffab4bd082af3e384d1de5f1ae01531`. The local launcher is under `runs/gate-extension-128-20261127/`. The remote output directories are `step96` and `step128`.

The initial post-submission check found the allocation pending for scheduler priority. Slurm estimated a start on 1 December 2026 at 10:35 Cairo time. Execution confirmation remains pending compute-node admission.

The four live `smolw_train` array tasks each held both K80s on `comp006`, `comp010`, `comp011` and `comp012`. Slurm test-only submissions for other nodes and shorter requested windows projected starts later than the existing job. The earliest estimate for job `384034` remained 1 December at 10:35 Cairo time.

### MOHESR continuation

At the user's request, stage the 96- and 128-update continuation on MOHESR under `/nfs/slurm/alex005/VirtualSink/experiments/qg-swa-20261127-extension-128-r1`. Transfer the original source archive, 64-update parent and frozen reader checkpoint, verify all SHA-256 checksums, and reuse the cached model files when their hashes match. The launch adapter maps file paths in memory and verifies the development case backgrounds, offsets and needle positions against the 64-update records. The source, optimizer state, training and development inputs, target rates and evaluation settings carry forward. MOHESR currently offers A100 MIG slices in the `main` partition. The launcher disables TF32 for the FP32 continuation.

MOHESR accepted job `17312` after the destination verified all inputs against manifest SHA-256 `fdc7cad8d7a4c3e9ca595c165561205008f9ec43eab22c31be81208dc5187d99`. The transfer preserved the full original checkpoint files. An isolated dependency directory matches Bibalex's Transformers 4.40.2, tokenizers 0.19.1 and NumPy 1.26.4. MOHESR uses its PyTorch 2.6.0+cu124 environment in place of Bibalex's 2.0.1+cu117. Bibalex job `384034` was put on a reversible user hold while the MOHESR continuation runs. Submission metadata, the verified manifest and the launcher are under `runs/gate-mohesr-20261127/`.

Job `17312` was allocated to `gpu1` and requeued on hold before the batch script began because Slurm could not retrieve the user environment. That held attempt was canceled. Replacement job `17313` passes a clean Slurm environment and sets the same runtime paths inside the launcher. The input and training settings are identical across attempts. The replacement launcher SHA-256 is `cf4e34cacaffd9905718e8de578d1deb8bfffefdeb35f92aeab139e85f12c12d`, and the manifest SHA-256 is `c343b4c544ed58dc914a656e5de81da1081cd2445a3a022a70ac0ec069bcab39`.

Job `17313` started at 23:11:38 Cairo time on 27 November 2026 on `gpu1`, allocated one A100 MIG 1g.20gb slice. The batch job reverified the manifest, passed all 18 tests and verified identical development backgrounds, offsets and needle positions. It restored the exact 64-update checkpoint and completed update 65 with finite loss and gradient norm in 22.36 seconds. It completed both evaluations at 23:40:18 Cairo time after 28 minutes 40 seconds.

| Updates | Learned / random exact passkeys | Learned / random answer NLL | Learned / random sampled text PPL | Eligible groups opened | Learned KV blocks read |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 on Bibalex | 1/4 / 0/4 | 1.615 / 3.604 | 50.06 / 45.78 | 28.16% | 754,549 |
| 96 on MOHESR | 1/4 / 0/4 | 1.941 / 3.899 | 52.94 / 48.95 | 25.48% | 682,289 |
| 128 on MOHESR | 1/4 / 0/4 | 2.026 / 3.606 | 52.30 / 50.01 | 25.53% | 683,857 |

The continuation preserved the recorded optimizer-step history through both checkpoint boundaries and evaluated the same case backgrounds, offsets and needle positions. The 128-update stage recorded the 96-update checkpoint SHA-256 `9e4efcefff00a03f5973ce073aa6178569cf96006e89441e21589dd1d38deb6b`. The gate recovered the same single passkey at all three checkpoints. Answer-position gold-block hits increased from 79 at 64 updates to 105 at 128 updates, while exact recall stayed level and answer NLL worsened. The 128-update gate used 70,692 fewer KV block reads than at 64 updates. Both MOHESR checkpoints still exceeded the 25% opening ceiling and had worse sampled text perplexity than their matched random controls. The MOHESR always-open reference recovered 3/4 at 17.84 PPL, matching the rounded Bibalex metrics. The joint criterion remains unmet on this four-passkey development sample.

The MOHESR completion evidence is under `runs/gate-mohesr-20261127/`, archive SHA-256 `d2021e81fd6e57c6b2ae4111925bd2e75f97042ddad55de3ed99c4e649bb3733`.

## 1–2 December 2026

The longer campaign follows [CAMPAIGN.md](CAMPAIGN.md). MOHESR ran the four 512-update readers in job array `18214` and started the six 512-update gate arms in array `18215`, with one job active at a time. The release archive SHA-256 is `e4284f3f30590c2cd7350907590d3f72fb046da683d57eeee4af463615494cbd`. All 19 sanity tests passed on the first allocated A100 MIG slice. All four reader jobs completed and recovered 8/8 development passkeys. Their full-token text perplexity ranged from 18.957 to 19.095.

Seed `20261128` in the 10% pre-RoPE arm completed all 512 gate updates. Its development results follow.

| Mode on the frozen reader | Exact recall | Text PPL | Eligible gate openings |
| --- | ---: | ---: | ---: |
| Learned | 8/8 | 31.49 | 8.34% |
| Exactly matched random | 0/8 | 32.40 | 8.34% |
| Always open | 8/8 | 19.00 | 100% |
| Pure window | 0/8 | 34.90 | 0% |

The learned gate improved recall and perplexity over matched random on this development seed. Its text NLL was approximately 0.505 nats per token above the unconditional reference, exceeding the 0.02-nat tolerance in the campaign. The pure-window row uses the trained reader weights with retrieval disabled.

The learned gate executed 447,427 cold KV block reads and skipped 4,910,141 of the always-open opportunities. Across the 512-step gate run, median pre-clipping gradient norm was 0.205 on 256 passkey updates and 0.171 on 256 text updates. Twenty-four passkey updates and zero text updates exceeded the 1.0 clipping threshold.

A checkpoint save in `18215_1` failed on the shared NFS filesystem. Both completed post-RoPE readers and the completed 10% gate also had truncated checkpoint files when checked through ZIP validation. The two pre-RoPE unconditional reader archives were readable. The remaining original gate workers failed before producing a valid checkpoint. Preserve the original development logs and rerun the affected jobs from their fixed seeds.

MOHESR returned `Disk quota exceeded` when creating the recovery directory on the shared filesystem and for both `/tmp` and `/var/tmp` on gpu3. The two recovery setup attempts ended before training, and the dependent jobs were canceled. The available development summaries, complete training logs and sealed cohort manifest were copied to `runs/campaign-20261128/evidence/`.

The sealed cohort contains 48 text windows and 48 passkeys from 24 PG-19 test books. Its manifest SHA-256 is `d77318b152ad8dca8eb9543f55f92d779bd2f0b50726904fa11836ca2efc0447`. The token-bank SHA-256 is `f9272753a354cbb638d4d22a7714f2e816838b0dbee170913a847d2afd1fb83c`. The holdout has no model scores in the original campaign.
