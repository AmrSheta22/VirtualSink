# Fixed-sink reader competence: completed factorial

The instruction-only intervention did not restore remote-reader generation. Near-query evidence copies made value selection reliable and enabled many whole-answer completions, with substantial remaining formatting and fact-order sensitivity. This supports diagnosing the remote-reading interface before further PPR investment. It does not establish that sinks cause the problem, that the model is generally incapable, or that distance alone explains it.

## Execution and independent verification

Bibalex job **273683** completed with exit code **0:0**, on unrestricted Slurm-selected **comp003**, from **2026-11-11 07:08:16 to 08:18:48 Cairo**. Allocated time was **4232 seconds (70m32s)**. All **192 outcomes** completed: twelve reused development backgrounds, three task families, both fact orders, two labels and four conditions. There is one checkpoint, not multiple training replications.

The frozen protocol is `docs/ppr-reader-competence-protocol-20261111.md`. Its pre-outcome archive and every historical release are preserved. All conditions retained the same fixed Bibalex checkpoint, SWA128 during prefill and decoding, original frozen sinks, original positions, two original oracle blocks at zero-based layers 16–23, and the original generation/scoring rules. C/D added copies without removing original oracle access. B/D repeated the original instructions verbatim, without repeating demonstrations. Fixed filler slots preserved evidence and query alignment.

Full-model CPU2.6/GPU2.0.1 parity, all eleven node tests, all 48 historical A replays, static visibility through all sixteen prediction steps, actual local-gather visibility for every payload token/head/layer during generation, and attention reconstruction passed. Maximum attention reconstruction absolute error was **7.8678e-6**. Independent client verification reproduced all inputs, output parsing, exact scores, candidate probabilities, NLLs, oracle selections, visibility records and report summaries. These checks establish execution integrity, not scientific confirmation.

## Registered outcomes

Every accuracy denominator below is **48**. “Whole answer” is the frozen normalized whole-answer endpoint: trim/case-fold, accept one final period and one matching outer quote pair. “Strict” only trims/case-folds. Neither endpoint accepts an answer merely because it appears inside extra prose.

| Condition | Instructions / facts | Whole answer | Strict | Forced choice | Mean gold sequence NLL |
|---|---|---:|---:|---:|---:|
| A | Original distant instructions; original remote oracle facts | 0/48 (0%) | 0/48 | 15/48 (31.25%) | 13.7421 |
| B | Repeated local instructions; same remote oracle facts | 0/48 (0%) | 0/48 | 19/48 (39.58%) | 14.0466 |
| C | Original distant instructions; local fact copies added | 19/48 (39.58%) | 2/48 | 48/48 (100%) | 3.9856 |
| D | Local instructions and local fact copies added | 25/48 (52.08%) | 10/48 | 48/48 (100%) | 3.0149 |

Mean token NLL was A **4.1993**, B **4.2927**, C **1.4885**, D **1.0834**. All unrestricted raw generations, termination reasons and candidate scores remain in the returned artifact. No substring rescue endpoint was substituted.

The **primary B−A whole-answer contrast is zero**. Both arms actually produced zero successful whole answers; this finding is not caused by failing a five-point effect-size target. Its bootstrap interval degenerates to [0,0] because every observed background contrast is zero; this is not population certainty. Forced choice improved by 8.33 points, exploratory background-clustered interval [0.00,16.67], while sequence NLL changed by +0.3045, interval [−0.0799,+0.7369]. The instruction repeat alone did not solve generation or reliably improve gold likelihood here.

Secondary whole-answer contrasts, in percentage points, using the frozen stratified background bootstrap:

| Contrast | Difference | Exploratory interval |
|---|---:|---:|
| C−A | +39.58 | [+33.33,+45.83] |
| D−A / D−B | +52.08 | [+45.83,+56.25] |
| D−C | +12.50 | [+6.25,+16.67] |
| Factorial interaction D−B−C+A | +12.50 | [+6.25,+16.67] |

These are conditional on twelve development backgrounds and one checkpoint. Labels, fact orders, heads, tokens and forwards are not independent replications. Reuse, small numbers of backgrounds and missing training-seed replication limit generalization; confirmation remains sealed.

## Task and fact-order diagnosis

Each family has sixteen cases per condition. All A/B whole-answer scores were zero.

| Family | C whole answer | D whole answer | D strict | D forced choice |
|---|---:|---:|---:|---:|
| Colors | 0/16 | 3/16 | 3/16 | 16/16 |
| Phrases | 3/16 | 6/16 | 6/16 | 16/16 |
| Code lookup | 16/16 | 16/16 | 1/16 | 16/16 |

Code lookup succeeds in both fact orders under the pre-existing normalized whole-answer rule, but most responses are quoted values such as `"north_gate"`. C strict code accuracy is 0/16 and D strict code accuracy is 1/16. This demonstrates strong local value/binding competence with a persistent bare-string formatting mismatch, rather than perfect strict output compliance. The matching-quote rule was frozen before this experiment; it was not added to rescue these outputs.

Phrase performance remains sharply order-sensitive: D gets **6/8 value-first** cases and **0/8 relation-first** cases. Colors remain mostly extra prose, including locally correct-value sentences that still fail the registered whole-answer score. Thus local task competence is not uniformly solved across all families and orders. This is also not a color-only gain: local copies substantially improve phrases and code, and forced choice becomes perfect in all three families.

## Decision and focused next experiment

The branch supported most clearly is **local capability with an inadequate current remote-reading configuration**, especially for code lookup. Instruction availability alone was not enough. C/D duplicate evidence and alter local representations, so their advantage cannot be identified as a pure positional effect or a unique RoPE, layer, sink or model defect. The sinks were fixed throughout and this experiment supplies no sink-causal comparison.

Keep PPR expansion deferred. A router that supplies these same two correct blocks at the current interface has already been given the oracle advantage and still produces zero whole answers. Better graph ranking is not the demonstrated bottleneck yet.

The recommended next bounded diagnostic is **earlier oracle exposure at the same read budget**: compare the current upper eight reading layers (16–23) with the middle eight (8–15), keeping the same two unique blocks, eight active reading layers, fixed checkpoint/sinks, causal SWA prefill, inputs, generation and scoring. Use B (remote facts with local instructions) and D (the corresponding local-copy capability control), all three families and both orders. Unlike simply enabling all 24 layers, this keeps the number of remote layer-block reads fixed. Earlier exposure tests whether subsequent computation can integrate retrieved facts; it does not by itself isolate positional compatibility. Freeze that follow-up separately before execution, and investigate the positional interface if the matched earlier-layer test remains inadequate. Preserve both strict and normalized endpoints and the phrase order split.

No additional job or confirmation run was launched for this update. The original Bibalex diagnostic has **3459 allocated seconds (57m39s)** remaining after this run; known campaign allocation is **19456 seconds (5h24m16s)**, excluding the still-unverified historical MOHESR job 14479. There is no budget reset or bounded-memory/efficiency claim.

## Evidence locations

- Raw scores and traces: `artifacts/ppr-reader-competence-20261111-bibalex-r1/node-results/study/results/scores.jsonl`
- Machine report: `.../node-results/study/REPORT.json`; per-family/order summaries and clustered contrasts retained.
- Client verification: `artifacts/ppr-reader-competence-20261111-bibalex-r1/CLIENT-VERIFICATION.json`
- Returned archive SHA256: `66a1fb6d0baef0157c20f5569fe7a8c8120419d492a29105d4b3c1b347276641`
- Scores SHA256: `8e61c117de508a0acf60c5a2a8d3a97bacf27b41807f2ebb0246fef31ad8fb14`
