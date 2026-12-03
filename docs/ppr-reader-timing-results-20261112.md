# Oracle reading timing: earlier exposure did not fix the reader

Moving the two oracle blocks from zero-based layers 16–23 to 8–15 did not improve unrestricted generation in B. It substantially worsened forced choice and gold likelihood. D retained strong local value-selection capability and the same aggregate normalized whole-answer score. This is evidence against this particular earlier schedule as a remedy; it does not rule out every integration-opportunity hypothesis or identify a unique positional, representation or sink cause.

## Completion and integrity

Bibalex job **273951** completed **0:0** on unrestricted Slurm-selected **comp009**, from **2026-11-12 02:36:47 to 03:15:01 Cairo**. Allocated time was **2294 seconds (38m14s)**. All **96 new evaluations** completed: B and D, twelve backgrounds, all three task families, both labels and both fact orders. The **96 verified upper-schedule B/D outcomes** were reused without rerunning them.

The frozen protocol is `docs/ppr-reader-timing-protocol-20261112.md`. The checkpoint, original frozen sinks, SWA128 during prefill and decoding, two global 32-token oracle blocks shared across heads, real/sink positions, prompts, reserved filler, local-copy locations, generation cap/termination and scoring rules were unchanged. Only the active remote-reading interval changed. The old reader/scorer bytes and original raw B/D records are retained as hashed inputs; historical releases were not overwritten.

All fifteen node tests passed. The unchanged upper default's complete-model CPU fixture was bit-identical to the archived fixture; CPU/GPU and packed/cached-query parity passed for the upper default and middle oracle schedule. Every new input/intervention and SWA-prefill cache hash matched its reused counterpart. Actual kernel arguments were checked in all phases: no context remote reads; exactly the original two blocks at layers 8–15 and nowhere else. Local instruction/fact-copy visibility passed for every token/head/layer through actual generation, with static checks through sixteen steps. All attention reconstructions passed; maximum absolute error was **6.4969e-6**. Model and prefix identities passed before/after evaluation.

Independent client verification reproduced all 96 raw inputs, output parsing, endpoints, oracle selections, per-phase budgets, visibility proofs and the combined report. Archive SHA256: `205a0971e3b2f8dffa3a76f65765daa3eceb707f680e76206f30bad431e91bb4`. New scores SHA256: `70e73555a95098bd7657c481d613e65de7f0fbf89149914b7b48e745d0ff1973`.

## Registered outcomes

Each row below has **48** cases. B has local instructions and the original distant oracle facts. D additionally has the unchanged near-query fact copies. “Whole answer” retains the pre-existing normalization accepting one final period and matching outer quotes; “strict” only trims/case-folds. Neither accepts a target embedded inside extra prose.

| Condition / schedule | Whole answer | Strict | Forced choice | Mean gold sequence NLL | Mean token NLL |
|---|---:|---:|---:|---:|---:|
| B, upper 16–23, reused | 0/48 | 0/48 | 19/48 (39.58%) | 14.0466 | 4.2927 |
| B, middle 8–15, new | 0/48 | 0/48 | 7/48 (14.58%) | 18.6331 | 5.8855 |
| D, upper 16–23, reused | 25/48 (52.08%) | 10/48 | 48/48 | 3.0149 | 1.0834 |
| D, middle 8–15, new | 25/48 (52.08%) | 9/48 | 48/48 | 3.1824 | 1.1387 |

The primary middle-B minus upper-B whole-answer contrast is **zero**. Both actually generated zero successful whole answers; a five-point useful-effect threshold did not cause this finding. The empirical bootstrap interval [0,0] degenerates because every observed whole-answer contrast is zero and must not be read as population certainty.

Exploratory paired uncertainty, clustering backgrounds within task family after averaging labels/orders:

| Middle minus upper | Effect | Background-bootstrap interval |
|---|---:|---:|
| B forced choice | −25.00 percentage points | [−41.67,−8.33] |
| B gold sequence NLL | +4.5865 | [+3.5446,+5.4539] |
| B gold token NLL | +1.5927 | [+1.2531,+1.8975] |
| D normalized whole answer | 0.00 points | [−6.25,+6.25] |
| D strict whole answer | −2.08 points | [−10.42,+6.25] |
| D gold sequence NLL | +0.1675 | [+0.1127,+0.2111] |

These are twelve reused development backgrounds and one checkpoint, with four backgrounds per family. Labels/orders/heads/forwards are not independent units. There is no training-seed uncertainty or sealed confirmation, and the D interval does not establish equivalence.

## Failure pattern and family/order detail

**Every one of the 48 middle-B cases generated the same wrong answer, `Valkyria`.** They ended normally after four generated tokens: 43 by newline, five by EOS. None reached the generation cap. The word is absent from all 48 B inputs and is not hard-coded in the reader, renderer, decoder or scorer sources checked. This is a degenerate model-output pattern under the tested intervention, not a substring-scoring issue. Execution checks alone cannot identify its internal cause.

Each family has sixteen cases per schedule/condition:

| Family | B upper choice | B middle choice | B upper NLL | B middle NLL | D upper whole | D middle whole | D middle strict |
|---|---:|---:|---:|---:|---:|---:|---:|
| Colors | 6/16 | 2/16 | 4.8635 | 8.3748 | 3/16 | 3/16 | 2/16 |
| Phrases | 7/16 | 2/16 | 19.2805 | 25.1181 | 6/16 | 6/16 | 4/16 |
| Code lookup | 6/16 | 3/16 | 17.9956 | 22.4063 | 16/16 | 16/16 | 3/16 |

All B whole-answer and strict results remain zero in every family and order. D's phrase successes remain **6/8 value-first and 0/8 relation-first** under both schedules. Code remains 8/8 normalized in both orders, often with quoted values; bare-value strict formatting is still weaker. D's aggregate whole-answer equality hides two previously correct cases becoming incorrect and two previously incorrect cases becoming correct. Thirty-five of 48 D raw generated-token sequences are identical across schedules; it is not an invariant control.

Descriptive original-fact attention mass, averaged over question tokens/heads/all 24 layers, rose in B from **0.02225 to 0.02917** while answer quality worsened. D's corresponding mass fell from **0.01456 to 0.00822**. These are masses on original remote fact spans, not all remote block tokens or copied-fact attention. Layer identities differ by design; these measurements do not identify a causal attention-mass, sink or positional mechanism. Sink tensors were fixed throughout.

## Read budget and allocation

Both schedules provide **16 logical remote layer-block reads per post-prefill query**: two blocks at eight layers. The fields named `remote_key_vectors` count corresponding key positions per query head (512 per query summed across layers), not head/group replicas or bytes; see the artifact's `READ-COUNT-UNITS.md`.

Actual total logical remote layer-block reads, including candidate scoring and generation:

| Condition | Upper | Middle | Generated tokens upper / middle |
|---|---:|---:|---:|
| B | 38,400 | 32,512 | 560 / 192 |
| D | 36,752 | 36,816 | 457 / 461 |

The lower B total reflects early wrong-answer termination under unchanged stopping rules, not a reduced per-query read budget or an efficiency success. No complete-system performance, offload or bounded-memory streaming claim follows.

Known campaign allocation is now **21750 seconds (6h02m30s)**, excluding unreachable/unverified historical MOHESR job 14479. The original Bibalex diagnostic has **1165 seconds (19m25s)** remaining. No additional job was launched for this update; there is no budget reset.

## Decision

Do not adopt 8–15 as a fix or expand PPR on this evidence. The supplied blocks are already correct; moving this fixed-budget oracle opportunity earlier produces a stronger remote-only failure. Later layers may provide more useful query/key/value representations, and positional compatibility remains a candidate, but neither explanation has been isolated. Moving the layer interval necessarily changes which fixed trained projections and historical representations perform the reads, so the result is not a pure measure of available reasoning depth.

Retain upper 16–23 as the reference for the next reader diagnosis. A focused candidate is a **remote positional-interface control**: hold selected raw historical K/V, block IDs, upper-eight schedule, sinks, local context and scoring fixed, and compare native distant RoPE with a registered counterfactual near-relative rephasing of remote keys. This would test rotary-logit compatibility without adding local evidence copies. It remains a mechanistic ablation: unchanged historical values/hidden states still encode their original context, so it would not be a complete position-only or production-routing solution. Freeze its exact coordinate mapping, visibility and budget before execution; do not automatically search multiple offsets or gate policies.

The current evidence supplies no PPR-specific advantage. Remote-reader competence and exact output compliance remain the priorities.

## Artifacts

- `artifacts/ppr-reader-timing-20261112-bibalex-r1/CLIENT-VERIFICATION.json`
- `.../node-results/study/REPORT.json` and `REPORT.md`
- `.../node-results/study/results/scores.jsonl`: all new raw outputs, candidates, attention traces, visibility and actual read counters.
- `.../upper-BD.jsonl` and provenance: unchanged reused outcomes.
- `.../protocol.json`, `release.tar.gz`, source manifest and archived old reader/scorer: pre-outcome sources and settings preserved.
