# Completed Qwen two-size mixture study

Completed **26 November 2026 at 17:18 Cairo**, with a successful final independent audit. All eight runs completed 4,096 updates / 16,777,216 input tokens and passed checkpoint qualification. No numerical divergence. All 96 development and 216 reference-confirmation cells are complete. The paired seeds were verified on the same host with distinct GPUs for every model/rate combination. No jobs remain active.

**Neither selected recipe improved on matched StreamingLLM overall.** Development selected the 3× starting-rate pair for both Qwen sizes: K=3e-4, V=3e-3. The 10× pair (K=1e-3, V=1e-2) had slightly worse confirmation means. Both schedules started at peak without warmup. Backbones stayed frozen FP32; only four-slot full-valued native-GQA KV prefixes trained.

## Matched reference-confirmation baseline values

These are equal-domain **post-eviction** PPL values: average document CE within each of books, web and science, weight domains equally, average the two seeds for trained methods, then exponentiate. Lower is better. All policies score identical targets within each document. Eighteen reference documents, six per domain, were used; these texts had previously been examined with Pythia and are not claimed globally fresh.

| Model | StreamingLLM | Frozen training prefix | Trained 3× | Trained 10× | Selected 3× vs StreamingLLM |
|---|---:|---:|---:|---:|---:|
| Qwen 0.5B | **15.0936** | 15.1024 | 15.1356 | 15.1570 | +0.2781% worse |
| Qwen 1.5B | **11.0594** | 11.0621 | 11.0845 | 11.1044 | +0.2270% worse |

Selected-minus-StreamingLLM 97.5% paired seed/document bootstrap intervals: 0.5B **[+0.1151%, +0.4505%]**; 1.5B **[+0.1069%, +0.3602%]**. Both seeds separately show a regression: 0.5B +0.2827% / +0.2735%; 1.5B +0.2294% / +0.2245%.

The selected recipes also trail their frozen training-prefix controls on balanced post-eviction PPL: 0.5B +0.2194% (97.5% interval +0.0815% to +0.3658%); 1.5B +0.2019% (+0.0926% to +0.3149%). Thus the result does not show an adaptation benefit over leaving the initialized prefix frozen.

All-region selected-minus-StreamingLLM results also regress: 0.5B +0.6326% (97.5% interval +0.3032% to +0.9562%); 1.5B +0.3465% (+0.0728% to +0.5672%). The post-eviction and all-region results are separate endpoints over different target sets.

## Domain breakdown: selected 3× vs StreamingLLM

| Model | Domain | StreamingLLM post PPL | Trained post PPL | Change | 97.5% interval |
|---|---|---:|---:|---:|---|
| 0.5B | Books | 17.9777 | 18.0014 | +0.1318% | [+0.0601%, +0.2043%] |
| 0.5B | Web | 17.4890 | 17.5618 | +0.4158% | [+0.1863%, +0.6492%] |
| 0.5B | Science | 10.9365 | 10.9679 | +0.2869% | [−0.1329%, +0.7331%] |
| 1.5B | Books | 12.5302 | 12.5455 | +0.1219% | [−0.0362%, +0.2977%] |
| 1.5B | Web | 12.8317 | 12.9255 | +0.7315% | [+0.4975%, +1.0228%] |
| 1.5B | Science | 8.4130 | 8.3986 | −0.1703% | [−0.3659%, +0.0464%] |

The small 1.5B science improvement has an interval crossing zero. It does not establish a science-domain gain. The clearest common regression is web prediction.

## Learning-rate comparison

Development-only equal-domain post-eviction PPL:

| Model | 3× | 10× | Selected |
|---|---:|---:|---|
| 0.5B | 16.6745 | 16.7132 | 3× |
| 1.5B | 12.3123 | 12.3385 | 3× |

The selection was sealed on 26 November at 06:53 Cairo before confirmation scoring. Both rate arms were retained for the fixed confirmation comparison.

On confirmation, 10× minus 3× balanced post-eviction PPL is +0.1414% for 0.5B (97.5% interval −0.0120% to +0.2980%) and +0.1796% for 1.5B (−0.0067% to +0.3993%). Both primary intervals include zero, so do not claim a resolved overall rate difference at that interval level. Both seed means favor 3×. For 1.5B science, 10× is +0.5115% worse than 3× (97.5% interval +0.1573% to +1.0056%). All-region differences favor 3× more clearly, but are secondary endpoints.

These intervals use 20,000 paired seed/whole-document bootstrap resamples. With two seeds and six documents per domain, precision and generality are limited; no familywise significance claim is made for secondary comparisons.

## Cost, limits and interpretation

Each 0.5B run trained for approximately 23.4–24.5 hours, each 1.5B run 40.2–41.1 hours. Allocated GPU-hours: training **260.40**, development **15.45**, confirmation **33.34**, excluding discarded preflight probes. All stayed within the declared 768/32/64-hour phase caps. Trainable KV parameters were 24,576 for 0.5B and 57,344 for 1.5B. Cache capacity and model-specific inference paths matched their controls; no serving-cost advantage is established.

The proposed larger mixture and higher starting rates **did not produce a streaming-quality gain over StreamingLLM in this study**. Among the two tested rates, 3× was selected, but neither should be described as a quality improvement on the matched baseline. This does not prove that every possible KV training recipe fails, or identify whether data, schedule, initialization, objective or parameterization is responsible.

The historical 1× recipe was not trained under the new mixture/budget/schedule. Its historical development PPL 19.1039 used different books. The supplemental old-checkpoint rescoring job 367958 was **canceled before execution at the user's request** and was not resubmitted. Thus no matched historical-1× comparison is reported. The StreamingLLM scores above are from the original authorized confirmation pipeline.

![Qwen confirmation comparison](/E:/repos/VirtualSink/artifacts/qwen-kv-mixture-scale-20261124-v3/qwen-mixture-results.png)

Artifacts: [statistics](/E:/repos/VirtualSink/artifacts/qwen-kv-mixture-scale-20261124-v3/statistics.json), [final audit](/E:/repos/VirtualSink/artifacts/qwen-kv-mixture-scale-20261124-v3/FINAL-VERIFIED.json), [selection](/E:/repos/VirtualSink/artifacts/qwen-kv-mixture-scale-20261124-v3/selection.json), [SVG](/E:/repos/VirtualSink/artifacts/qwen-kv-mixture-scale-20261124-v3/qwen-mixture-results.svg), [PDF](/E:/repos/VirtualSink/artifacts/qwen-kv-mixture-scale-20261124-v3/qwen-mixture-results.pdf).

Statistics SHA256: `a42387b220d55bfcde2f23a034e7c3b5e6a33e19ae459ccd6b68e1f8247cd38a`. Scientific source SHA256: `be3a81325f49dd95c6d9f892b50fe49ba41da8c329b800ea19b3e018c1d51da7`.

## Evidence about continuing training

The 4,096-update endpoint was a fixed budget; it does not establish convergence. Inspection of both 3× seeds for both sizes found finite, nonzero late gradients and no clipped updates. Median global gradient norms over the last 256 updates were approximately 0.0556–0.0564 for 0.5B and 0.0305–0.0309 for 1.5B. These are raw norms, not parameter-count-normalized comparisons of remaining learning capacity.

For the selected seed 1730, fixed training-anchor CE over the last 512 updates changed from 0.452949 to 0.454270 (0.5B) and 0.132184 to 0.132328 (1.5B), both slightly worse. The two-seed mean anchor also worsened over that interval. Earlier anchor improvement and late flattening cannot separate optimization convergence from cosine-schedule effects. At the final update, used K/V rates were approximately 4.41e-11 / 4.41e-10; the next rates are zero. Final actual KV update norms were around 1e-10 for K and 1e-9 for V.

This anchor consists of 1,023 targets from excluded training-source text and does not exercise eviction. Intermediate held-out streaming losses were not recorded; only final checkpoints were development-evaluated. Thus the available loss trajectory does not establish that useful held-out improvement remains. Nonzero stochastic gradients alone are insufficient. A bounded continuation would require an explicitly restarted nonzero schedule and periodic development streaming evaluations against the parent checkpoint, with any later confirmation treated as already examined unless new documents are reserved. No continuation job was submitted during this assessment.

![Observed continuation evidence](/E:/repos/VirtualSink/artifacts/qwen-kv-mixture-scale-20261124-v3/continuation-evidence.png)
