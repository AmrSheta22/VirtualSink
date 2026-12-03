# Frozen KV on alternating windows — final results, 29 October 2026

All three seeds completed. No weights or sink tensors were optimized. Independent verification checked18 finite loss arrays, identical targets, regional aggregates, all three physical-prefix oracles, frozen-prefix hashes, and checkpoint/source identities. Recomputed no-sink streaming loss arrays match the original experiment bit for bit.

| Policy | Continuous400K PPL | Reset8192 PPL |
|---|---:|---:|
| none | 31.66654 | 30.34987 |
| frozen | 22.65455 | 23.03458 |
| zero_value | 30.92345 | 31.17894 |

Four captured frozen KV slots reduce PPL by28.459% in continuous streaming and24.103% on reset segments, relative to the SAME alternating checkpoints without sinks. Four slots count against each layer's512/2048 inclusive budget; retained logical KV remains56.206MiB. The captured entries come from four training-prefix tokens, with no test-prefix fitting.

Zeroing their values leaves only a2.35% streaming PPL benefit and worsens reset PPL by2.73%. Thus nonzero value vectors account for most of the observed benefit in this setup; it is not explained by attention-mass absorption alone. This does not establish that all four slots are necessary: almost all virtual attention goes to the first slot. No one-slot ablation was performed.

## Three seed results

| Seed | No-sink stream PPL | Frozen stream PPL | Zero-value stream PPL | Frozen reset PPL |
|---|---:|---:|---:|---:|
| 1729 | 31.65959 | 22.66271 | 30.86313 | 23.04310 |
| 2718 | 31.52926 | 22.65045 | 30.91308 | 23.03099 |
| 3141 | 31.81139 | 22.65048 | 30.99428 | 23.02967 |

## Attention and resource measurements

none, stream: mean scoring time552.54s.
none, reset: mean scoring time532.59s.
frozen, stream: mean scoring time819.40s. Mean virtual attention26.305%; slot-wise percentage points 26.1998, 0.0388, 0.0241, 0.0423.
frozen, reset: mean scoring time785.40s. Mean virtual attention26.567%; slot-wise percentage points 26.4281, 0.0513, 0.0309, 0.0569.
zero_value, stream: mean scoring time821.87s. Mean virtual attention29.941%; slot-wise percentage points 29.8368, 0.0377, 0.0255, 0.0411.
zero_value, reset: mean scoring time798.30s. Mean virtual attention29.497%; slot-wise percentage points 29.3344, 0.0568, 0.0378, 0.0678.

The frozen decoder takes approximately48% longer for streaming in this implementation, despite equal retained KV capacity. The comparison is not a claim of equal compute or inference speed. All timestamps and scores are saved with the source hashes.

For context, the separately trained original full-attention control scored21.62776 PPL on the same reset8192 protocol, versus23.03458 here (about6.50% higher). No full400K retained-context comparison was run.

Limitations: three data-order checkpoints share one previously inspected EOS-concatenated PG19 stream; this is an after-training intervention, not sink-aware training or evidence of arbitrary long-range retrieval. Repeated evaluation/corpus reuse limits novelty and generalization. Gate tolerances were unchanged.

Slurm: preparation218548; gate array218549; evaluation array218550; report218551, completed29October00:48 Cairo. Source and raw results: artifacts/alternating-frozen-kv-20261028/report.json and independent-verification.json.
