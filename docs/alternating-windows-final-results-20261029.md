# Final alternating-window results — 29 October 2026

All12 training jobs and13 evaluations completed successfully on Bibalex. Independent verification checked10 finite400000-token loss arrays, identical streaming targets, regional CE aggregates,48-block reset aggregates, and all256 training updates per run. Remote source hashes were also independently checked before collection. All averages below use mean cross-entropy before exponentiation.

| Architecture | Continuous400K PPL | Reset8192 PPL | Retained KV MiB | Mean training step seconds |
|---|---:|---:|---:|---:|
| alternating | 31.66654 | 30.34987 | 56.21 | 50.84 |
| wide | 32.61370 | 29.66485 | 89.96 | 56.17 |
| local | 30.88723 | 30.68014 | 22.46 | 45.92 |
| full | Not evaluated | 21.62776 | Not a continuous cache | 101.72 |

Alternating512/2048 beats all2048 continuous-streaming PPL by2.904%, but is2.309% worse on reset8192 segments. All512 has the best bounded-cache streaming result; full attention has the best reset-context result. Alternating retains37.52% fewer logical KV elements than all2048. Training peak allocation is essentially identical for those two arms (approximately3.29GB), so cache savings are not training-memory savings.

Every trained architecture uses the same135M pretrained backbone and4.194304million training predictions per seed, with three matched data-order seeds. Reset evaluation uses48 independent8192-token segments (393216 predictions). Full attention was NOT evaluated with400K retained context. Frozen pretrained wide reference: streaming PPL56.02304, reset PPL59.05563.

## Seed-level streaming perplexities

| Data-order seed | Alternating | All2048 | All512 |
|---|---:|---:|---:|
| 1729 | 31.65959 | 32.57434 | 30.88687 |
| 2718 | 31.52926 | 32.37840 | 30.79860 |
| 3141 | 31.81139 | 32.89041 | 30.97646 |

Limitations: same previously inspected EOS-concatenated PG19 stream for all seeds; no independent-document or statistical significance claim;400K is processing length, not directly addressable context; no retrieval benchmark. Results do not establish universal superiority of alternating attention. The separate frozen-KV intervention is still a separate test and is not included in these results.

Provenance: artifacts/alternating-windows-20261027-r2/report.json and independent-verification.json; Slurm training218458, evaluation218461, final report218462 (completed29October03:44 Cairo).
