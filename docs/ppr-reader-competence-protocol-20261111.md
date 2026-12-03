# Fixed-sink reader competence factorial

Registered before new outcomes on 2026-11-11. This development diagnostic follows the completed Bibalex job 273552, preserved in `artifacts/ppr-swa-reader-20261110-bibalex-r5`. That experiment produced zero whole-answer successes in all three arms. Oracle access improved forced choice from 12.5% to 31.25% and mean gold sequence NLL from 17.339618 to 13.742089. These are evidence sensitivity, not established generation competence or PPR efficacy.

## Question and fixed intervention

Primary hypothesis: restoring the original answer/task instructions to the local window improves oracle-reader whole-answer accuracy (B minus A). A minimum useful improvement is five percentage points. This is an effect-size target, not a code correctness check or automatic success/failure cutoff. Report absolute accuracy, uncertainty and all task/order outcomes even if the target is missed.

| Condition | Instructions | Evidence |
|---|---|---|
| A | Original distant prefix | Original two remote oracle blocks |
| B | Same prefix plus verbatim local repetition | Same remote oracle blocks |
| C | Original distant prefix | Same remote oracle blocks plus near-query fact copies |
| D | Same prefix plus verbatim local repetition | Same remote oracle blocks plus near-query fact copies |

Every condition uses the exact successful r5 Bibalex checkpoint (291-tensor SHA256 `5b0cf9a4e9466b0fc5626fa68c1ad1d865c05ba27ffcb142050559f80d30af5f`), frozen original sink tensors (SHA256 `ce65e834f82cc3feb40c9e50d442cabdb2e09e7b3ff39fbe8bfefff5ff954ac6`), SWA128 including prefill, real absolute positions, two global remote blocks at zero-based layers 16–23, and ungated attention. The exact frozen reader/scorer source is inherited. There is no training, sinks-off condition or PPR condition.

The repeated instructions are the verbatim original prefix: “Read the records. Follow the reference to its final value. Answer with only that value and a newline.” Code lookup also repeats its original instruction to evaluate aliases first, then use that result in locations. Demos are not copied. Near facts retain each condition's registered fact order. All local slots occupy reserved neutral filler immediately before the unchanged query. Their widths are fixed using all eight possible label lengths before scoring; disabled slots retain original filler. Nothing is inserted or shifted. A is token-identical to the historical oracle input.

Static token-ID/position proofs cover all 16 prediction steps, even if generation stops early. At runtime an observational wrapper checks each payload token in the actual first 128 gathered local indices, for every query head and layer, including each actual generation prediction. It does not modify attention weights, Q/K/V, sinks, logits or generation. A must also replay the archived context-cache digest, generated IDs, exact scores and eight candidate log probabilities (absolute tolerance 1e-4). A replay failure stops execution and is classified as an implementation/reproducibility problem.

## Units, endpoints and bounded execution

Use the same twelve development backgrounds: four each for color_bridge, phrase_bridge and code_lookup, two counterfactual labels and both fact orders. Neutral distractors, distance 6144, query phase 23: 48 cases per condition, 192 total. These are exploratory reused development backgrounds; confirmation remains sealed and no new training seeds are inferred. Bootstrap backgrounds within task families after averaging labels/orders; one checkpoint means no training-seed uncertainty. Report all three families and both orders. Primary B−A; secondary C−A, D−A, D−B, D−C and D−B−C+A interaction.

Keep normalized whole-answer and strict whole-answer accuracy, unrestricted greedy generation, eight-way forced choice and gold sequence/token NLL together. The original 16-token cap, newline/EOS termination and two-leading-blank handling remain fixed. “Target appears somewhere” may be descriptive only and cannot replace accuracy. Original-fact attention diagnostics refer only to the two remote spans; they do not measure attention to copied facts.

No adaptive prompt changes, early stopping for favorable scores, extra policies or automatic follow-on runs. Stop at 192 cases, a hard budget limit or an execution/identity/visibility error; preserve partial data and all historical outcomes. One unrestricted Bibalex GPU allocation is capped at **7680 seconds (2:08:00)**, including payload staging, CPU reference, tests, GPU checks and evaluation. No nodelist/exclusion. This consumes the previous diagnostic's remaining 7691 seconds without resetting its three-GPU-hour cap. Known prior campaign GPU allocation is 15224 seconds, excluding the unreachable, unverified MOHESR job 14479. Additional allocations require a recorded new decision. Full historical KV remains GPU resident; this is not bounded-memory streaming or an efficiency benchmark.

## Interpretation, fixed before outcomes

- B succeeds: instruction availability materially limits the remote reader. Repeat direct versus oracle with that corrected prompt before PPR.
- D succeeds but B fails: local task competence is demonstrated while the current remote-reading configuration is inadequate. Diagnose layer opportunity and positional interface with sinks fixed.
- D fails: establish simpler local one-hop copying, then two-hop binding, before further routing investment.
- Only colors improve: formatting explains part of the issue; phrase/code competence remains unresolved.

Report magnitudes and uncertainty rather than treating an arbitrary binary threshold as a software failure. C/D duplicate evidence, so their improvement cannot isolate a pure positional effect. Neither successful bookkeeping nor token-max retrieval gains establish a PPR-specific advantage.
