# Weighted single-slot mixture: completed results

Completed and independently audited at **12:00 Cairo on 22 November 2026**. All20 runs reached4,096 updates with16,777,216 input tokens each, and all checkpoints passed qualification. Development completed240 cells; fresh confirmation completed180 cells across18 documents and ten policies. No divergence. No jobs remain active.

**The best tested recipe is direct KV optimization with K learning rate1e-4 and V learning rate3e-4.** Both methods benefited slightly from separate learning-rate tuning. The residual MLP did not improve on tuned direct KV in this study.

| Method | Development-selected peak K LR | Peak V LR | Fresh PPL change vs own default |
|---|---:|---:|---:|
| Direct KV |1e-4 |3e-4 |−0.1876% |
| Residual MLP |3e-4 |1e-3 |−0.1878% |

These learning-rate improvements had97.5% bootstrap intervals below zero: direct[−0.2964%,−0.0731%], MLP[−0.3040%,−0.0766%]. Both are below the prespecified0.5% practical improvement threshold. Both seeds showed the improvement: direct−0.1872%/−0.1879%; MLP−0.1758%/−0.1997%. Rates were selected exclusively on the twelve development documents before fresh confirmation.

Fresh confirmation compares the independently selected recipe for each method, averaging document CE within domain, domains equally, and both paired seeds. Positive changes below mean MLP is worse.

| Selected MLP minus selected direct | PPL change |97.5% bootstrap interval |
|---|---:|---:|
| Equal-domain mean |+0.3509% |[−0.0191%,+0.7569%] |
| Books |−0.0263% |[−0.7444%,+0.9284%] |
| Web |+0.0673% |[−0.5717%,+0.6328%] |
| Science |+1.0151% |[+0.5029%,+1.5409%] |

The overall97.5% interval includes zero, so the primary contrast does not establish an overall difference at that interval level. Both seed means favor direct KV: MLP has+0.3692%/+0.3326% PPL. Science accounts for the clearest degradation; books and web do not resolve a difference. These are descriptive paired seed/document bootstrap intervals from20,000 resamples, with two seeds and no familywise significance claim for secondary comparisons.

| Fresh absolute PPL | Tuned direct | Tuned MLP |
|---|---:|---:|
| Books |12.7634 |12.7601 |
| Web |18.6434 |18.6560 |
| Science |13.9258 |14.0672 |

Against the natural four-token StreamingLLM control, tuned direct KV improves equal-domain PPL by0.5501% (97.5% interval[−0.7843%,−0.3422%]): books−1.4110%, web−0.1172%, science−0.1166%. The web/science intervals individually include zero. Against the frozen weighted one-slot control, tuned direct improves the equal-domain mean by0.4279%. This study keeps the weighted initializer fixed and does not isolate weighting's causal benefit.

The MLP trains599,040 parameters versus49,152 for direct KV (12.1875×), plus fixed buffers. Both inference artifacts contain only49,152 raw KV parameters, with no MLP. Across all ten runs per method, mean training time was12.96hours direct and13.41hours MLP; mean peak reserved GPU memory was3.830GiB and3.840GiB respectively. Timing is observed rather than a dedicated hardware-controlled speed benchmark. Allocated GPU-hours were264.71 training,22.78 development and10.51 confirmation, all below their400/48/24-hour caps; discarded qualification probes are additional and preserved separately.

Recommendation: retain the direct weighted single slot and use the selected lower V rate for this16.8M-token mixture recipe. The improvement over inherited rates is small. These results do not justify the tested residual MLP's extra training parameters; they do not rule out other generator architectures or broader hyperparameter searches.

![Development selection and fresh confirmation](/E:/repos/VirtualSink/artifacts/pythia-weighted-mixture-optimization-20261119-v2/optimization-results.png)

Artifacts: [statistics](../artifacts/pythia-weighted-mixture-optimization-20261119-v2/statistics.json), [independent verification](../artifacts/pythia-weighted-mixture-optimization-20261119-v2/FINAL-VERIFIED.json), [SVG graph](../artifacts/pythia-weighted-mixture-optimization-20261119-v2/optimization-results.svg), [PDF graph](../artifacts/pythia-weighted-mixture-optimization-20261119-v2/optimization-results.pdf). Scientific source SHA256 `5b9c06f1e10b55fe14621c5bf36864d4591024f157e32276e6a98f7974d9acc3`; statistics SHA256 `c24ab449a8569c3b682b29251e953c74a334101f4e2151bf2c06b904126294f2`.
