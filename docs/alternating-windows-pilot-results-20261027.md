# Alternating windows pilot — 27 October 2026

All three64-update pilot arms completed on Bibalex, with finite losses and
gradients and matching immutable pretrained/data/source identities. GPU
correctness gate218420 and decision218422 completed successfully. An independent
local recomputation of the decision from downloaded metrics also passed;
remote source-file SHA256 hashes were checked before advancement.

| Arm | Streaming PPL | Post2048 PPL | Beyond20480 PPL | Reset4096 block PPL | Retained KV MiB (FP32) |
|---|---:|---:|---:|---:|---:|
| alternating | 47.8826 | 49.2134 | 46.5238 | 40.8841 | 56.21 |
| wide | 47.8897 | 50.0638 | 48.3912 | 35.5025 | 89.96 |
| local | 44.6987 | 45.1885 | 41.8045 | 43.0311 | 22.46 |

Streaming results use32768 shared validation targets and a continuously carried
cache. Reset-block results use8 separate4096-token contexts. These are separate
protocols. The alternating arm matches all2048 overall streaming PPL, with
37.52% fewer retained KV elements. It is worse on reset-block PPL; the all512
control has better streaming PPL than both. Thus the pilot supports feasibility
and near-equivalence to the selected streaming baseline, not superiority of
alternating attention or a longer usable retrieval range. Training peak CUDA
allocation was approximately3.29GB for alternating and all2048, so retained-KV
savings must not be described as equivalent training-memory savings.

The unchanged predeclared streaming gate passed. At approximately17:58 Cairo,
the authorized larger run was submitted: array218458 (12 tasks, two concurrent,
three seeds and four architectures); evaluation array218461 depends on successful
training; report218462 depends on successful evaluation. Larger training starts
fresh from pretrained weights. Continuous400000-target evaluation applies to
finite-window models; common8192-token reset segments compare all architectures,
including the original full-attention control. These are not full400K-attention
results. No held-out test quality results are available at this stage.
