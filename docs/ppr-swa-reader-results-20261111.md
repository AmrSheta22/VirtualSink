# Fixed-sink SWA reader: completed results and decision

Bibalex job 273552 completed successfully on comp011 at 21:54 on10November2026,
after 32m 30s allocated time. All 144 evaluations finished. Slurm returned the
22.7MB evidence archive to login-local disk; it is now downloaded and SHA-verified
in the workspace. Runtime, source, input, model, log and output access on the
compute node used local disk, bypassing the failed BeeGFS path. Slurm chose the
node without a nodelist or exclusion list.

## Controlled comparison

All arms share the user-approved fixed Bibalex checkpoint, original frozen sink
tensors/positions, SWA 128 throughout context construction, and the same answer
rules. Oracle and direct read exactly two global historical blocks at each
question/answer query in layers 16..23. Context caches are identical across arms.
There are 12 development backgrounds, four per task, two counterfactual labels,
both fact orders and one training checkpoint:48 labeled cases per arm,16 per
task. Forwards, labels and orders are not independent replications.

| Arm | Generated whole-answer accuracy | Eight-way forced choice | Mean gold sequence NLL |
|---|---:|---:|---:|
| Local SWA + sinks |0/48|6/48 (12.5%)|17.340|
| Oracle + two evidence blocks |0/48|15/48 (31.25%)|13.742|
| Direct + two selected blocks |0/48|12/48 (25.0%)|14.844|

Strict and registered normalized generated-answer totals agree. Every task and
both fact orders have zero whole-answer successes. The primary oracle-minus-local
generated improvement is zero, below the prespecified useful5-point gain. Its
empirical bootstrap interval collapses to[0,0] because every observed outcome is
zero; this must not be interpreted as precise proof of a population-wide zero
effect or impossibility of eventual success.

Oracle forced-choice accuracy by task is 3/16 colors,4/16 phrases and8/16 code.
Direct is 2/16,4/16 and6/16; local is 2/16 in every task. Oracle code forced choice
is 3/8 value-first and5/8 relation-first; neither order generates final answers.
All per-order/task endpoints remain in the canonical report.

## What correct retrieval changes, and what it does not solve

The oracle's two selected blocks contain both required facts at every logged
retrieval query (100% coverage). Actual attention to fact tokens is nonzero.
Oracle lowers canonical gold sequence NLL versus local by 3.598 nats, exploratory
paired-background95% interval[-3.855,-3.362], and versus direct by 1.102 nats
[-1.285,-.924]. Token-normalized oracle/local change is-1.087 nats/token
[-1.248,-.949]. These intervals cluster labels/orders within backgrounds and
equally weight task families; they are conditional on this checkpoint.

Direct selection is imperfect: mean relevant-block coverage is 14.2%,16.3%,32.2%
for colors/phrases/code, with both blocks selected at 5.8%,6.7%,14.6% of the
logged group/query/layer decisions. Those decisions are not independent sample
units, and softmax-of-cosine scores are not calibrated relevance probabilities.

Thus correct retrieval affects prediction probabilities, but does not yet solve
the registered unrestricted-answer task. The result does not isolate sinks as
the cause: sinks are fixed on in every arm. No PPR was tested here.

## Readout issue found while inspecting the raw failures

The zero whole-answer score is not equivalent to never producing any correct
content. Oracle color outputs include the gold color inside extra prose in 6/16
cases (local4/16, direct1/16). For example, an oracle answer is “The color of
Vek870000a is black.” when the registered target is just “black”. This is an
explicitly post-hoc raw-text diagnostic, not a replacement accuracy endpoint.
The wrong color is also often produced. No phrase or code output contains its
complete target value even under this looser diagnostic. Their failures cannot
be explained solely by extra surrounding prose.

The benchmark places answer-format instructions and two worked examples at the
start of the8K context. They are outside the final local window and are not among
the two retrieved evidence blocks. Color/phrase question suffixes do not repeat
the value-only instruction; code does request the final location locally, but
its examples are still distant. Indirect propagation through historical hidden
states is possible, so this observation does not prove the instructions have
zero influence. It identifies an uncontrolled readout-availability issue worth
testing directly under the intended SWA architecture.

## Validation and limits

All eight portable regression tests passed on the compute node. Full-model
CPU 2.6/K80-Torch 2.0 parity passed for all three synthetic controls: maximum
full-vocabulary logit difference1.741e-5, identical argmaxes, within the frozen
combined 1e-4 tolerance. All recorded attention reconstructions passed; maximum
absolute error6.080e-6. Source fingerprints, fixed state/sink identities, raw
answers/NLL, all 144 cases, shared context identities, exactly-two-global-block
budgets and intervention schedules were independently checked after download.

These checks support execution consistency, not scientific confirmation or a
proof that every long-context reading mechanism is correct. The full-model
cross-runtime startup fixture is 256 tokens, not an independent rerun of every8K
case. HF constructor warnings about built-in sliding attention precede our
custom attention override; the actual gathered causal-SWA path is the one tested.
This checkpoint differs from the earlier MOHESR checkpoint by explicit user
authorization, so historical full-attention results cannot certify its competence.

## Decision and focused next experiment

Follow the user's oracle-failure branch: pause PPR complexity and diagnose task
competence/readout versus the sparse reading path. The next bounded test should
keep this same fixed-sink SWA reader and oracle schedule, crossing (a) distant
versus locally visible answer instructions and (b) remote-only evidence versus
near-query evidence copies. Ensure every added instruction/fact fits the actual
local window; overwrite filler slots rather than shifting historical evidence
positions or query alignment. Retain the current scorer and report raw text,
forced choice and NLL together. Do not retroactively relax the completed score.

If recent instructions repair the remote oracle, the previous readout condition
was material. If near evidence works but remote oracle does not, investigate
the sparse reading path/layer opportunity. If even near evidence with visible
instructions fails, competence/readout remains the prerequisite. This proposed
diagnostic is not launched by this report. There is no PPR-specific advantage
established, and no reason yet to expand PPR investment.

Known allocation for the entire campaign is 15,224 seconds (4h 13m 44s), excluding
unverified MOHESR job 14479. Bibalex's failed attempts plus successful job cost
3,109 seconds (51m 49s), leaving 7,691 seconds (2h 08m 11s) of its original3-hour
diagnostic cap. No budget is reset. All historical releases/outcomes and sealed
confirmation remain untouched.

Evidence root: `artifacts/ppr-swa-reader-20261110-bibalex-r5/node-results/study`.
Canonical tables and contrasts:REPORT.md/REPORT.json. Independent reconstruction:
CLIENT-VERIFICATION.json. Exact outputs and traces:results/scores.jsonl. Runtime
parity:port-gate.json. The complete returned archive and its SHA are retained in
the parent artifact directory.
