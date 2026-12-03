# Readout amendment: new development study, 6 November 2026

The stopped `ppr-clean-rebuild-20261106-v3` remains a failed qualification under
its ORIGINAL scoring/gate. Its72 records, source, metrics, failed gate and
scientific stop are immutable. User explicitly requested repair and continuation
after that outcome. This is one prospective development amendment, not an
execution recovery or retrospective conversion of those results into a pass.
New root: `ppr-clean-readout-20261106-r1`. This document is frozen before outcomes.

## What failed, and the bounded repair

Full attention answered all8 color cases with the correct color plus a period,
which whitespace/case exact matching rejected. It also returned an intermediate
alias in every code case, which punctuation normalization cannot fix. The
whole-question oracle sometimes emitted a leading blank line; the old generator
stopped at that first newline. Near sparse access solved7/8 phrase cases but0/8
colors and3/8 code cases under strict scoring. These findings concern task/readout
controls, not PPR. No direct/PPR comparison or confirmation was run.

Repair the prompt uniformly, not per example: two worked Question/Answer
demonstrations, one in each fact order, followed by an explicit Question and
Answer prefix for every task family. The code instruction states the two table
lookup operations. It does NOT reveal the actual intermediate ID, target value,
source positions, or candidate answers. Evidence syntax/geometry and local128 +
two32-token remote blocks are unchanged. The two demonstrations use independent
entities and two fixed labels for all backgrounds; actual labels remain balanced.

New backgrounds are870000–870003 for colors,880000–880003 for phrases and
890000–890003 for code. They are disjoint from the inspected830000-series screen
and all earlier studies. Retain the16-cell factorial (distractors x distance x
fact order x query phase) and two labels/background:384 prompts/policy. Distractor
pairs must have identical evidence positions, entities, query and base context.
Confirmation seed rule970000 with per-family offsets remains untouched; no
confirmation set is generated or examined by this release.

## Readout and endpoints registered before new outcomes

Unrestricted greedy generation, maximum16 new tokens, no candidate masking,
logit bias, constrained decoding, or answer-dependent prompts. Allow at most TWO
leading blank lines; terminate on a newline following nonempty text, a third
blank line, EOS or token cap. Store raw decoded text, all generated IDs, parsed
answer line, reason for termination and truncation. EOS is a terminator rather
than an ordinary answer token.

Primary generated answer match is exact after case/outer whitespace, ONE
terminal period, and ONE matching outer single/double/backtick quote pair.
No other punctuation, words, underscores, explanation prefixes, synonyms or
substrings are removed. Always also report strict case/whitespace exact match.
Prespecify intermediate-entity output as an error category. The repaired metric
applies equally to all new policies and is not used to replace old metrics.
Canonical answer NLL includes the literal value plus newline; it is NOT the
marginal probability of every accepted surface form. Report both sequence and
per-token NLL, canonical eight-choice sequence accuracy, normalized generated
accuracy, strict generated accuracy and truncation together.

## Competence gate and continuation

Run96 qualification records:12 backgrounds x2 labels x4 controls, all at the
fixed far/value-first/phase23/neutral cell. Controls: same-checkpoint full attention;
whole-question two-fact oracle; near-copy sparse semantic; and NEW near-copy full
attention. The last control separates local task/readout ability from sparse
context construction. All controls retain the same four frozen nonzero KV sinks.

The threshold remains75%. For EVERY family require BOTH:

1. Near-copy full attention normalized generated accuracy >=75%.
2. Full attention OR whole-question oracle normalized generated accuracy >=75%.

All families stay in the study. A failure ends this amended router campaign as
unqualified; no task subset, model shopping, further prompt grid or metric changes
in response to these new outcomes. This is a stricter two-part task/access gate,
not the previous full-or-sparse-near rule. Small-screen uncertainty is reported
over four backgrounds per family; qualification is a prerequisite, not a claim
of generalized competence. A different/stronger backbone would require a new
explicit research registration after this bounded attempt, not a hidden fallback.

If qualified, automatically run the SIX registered direct arms on the entire
384-prompt factorial: mean_stale, max_stale, max_refresh, headmax_refresh,
quest_refresh, representative_refresh. Layers0–15 retain pinned semantic context;
late question/suffix routes get the registered intervention, whole-question
oracle alone acts at all layers. Identical weights, gates off, local/remote reads,
features at query-time availability and no new learning. New normalized and
strict metrics are never pooled numerically with the old differently prompted
studies. Mean versus token-max replication is still a DEVELOPMENT comparison.

## Budget, verification, PPR decision

Charge the already used1,007 GPU-allocation seconds to the original12-hour StageA
cap (failed job23s + qualification983s + scientific-stop continuation1s).
New qualification <=2hours, direct replication <=9hours; combined hard Slurm
allocations plus prior usage are <=12hours. Runtime accounting includes startup,
all index/key scans, prefill, cached generation and candidate scoring. One
execution-fault recovery is allowed for this explicitly reauthorized amendment;
it must use a fresh attempt root and preserve the failed attempt, with compute
charged. Scientific failure is not an execution fault and cannot trigger recovery.

Before scoring, compare the new context path against pinned original logits,
and cached versus parallel suffix logits for all six direct and four control
policies across a block boundary, including three sequential decoded tokens.
Absolute/relative tolerance1e-4 remains unchanged. CPU tests must reject answer
substrings, wrong aliases, extra words, multiple periods and future graph leakage.
Numerical/test success is execution evidence only. Verify model/frozen-KV hashes
before and after; independently reconstruct endpoint arithmetic from raw outputs.

The primary PPR hypothesis/5-point minimum useful gain, background/seed
uncertainty, matched candidate graph, fact-order controls, gates/read budgets,
PPR-development12-hour and confirmation48-hour caps, power check and stopping
rules from the original registered protocol remain in force, now using this
prospective normalized whole-answer definition with strict accuracy alongside.
No PPR job is queued until direct token-max replicates positive forced-choice
gain without generated-answer harm and all competence prerequisites pass.
No learning is introduced; hard ungated top-k has no direct relevance gradient.

The harness retains historical Q/K/V. Full-system timing includes diagnostic
overhead; no serving speed or bounded-memory streaming claim. Exact transfer-byte
profiling and CPU-archive/GPU-LRU storage remain separately specified work, not
implemented advantages. All historical releases and unrelated work are preserved.
