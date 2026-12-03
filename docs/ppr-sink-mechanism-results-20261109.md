# Frozen-sink mechanism results — 9 November 2026

**Scope correction following the user's architecture clarification:** virtual
sinks belong to the SWA architecture. The completed sink-on/full-attention arms
tested a different attention regime from the intended model. Their numbers are
preserved below, but cannot establish that sinks or their positional clamp harm
SWA, or justify removing/changing sinks in the SWA routing architecture. The
earlier recommendation to use sinks off as the primary routing setting is
withdrawn. Full attention without sinks remains a task-competence control.

MOHESR job 14396 completed successfully at 03:28:50 Cairo on 9 November, after
1h 1m 30s allocated GPU time. All 192 interventions finished: the same 48 archived
inputs under four sink conditions, 12 independent backgrounds (four per task),
two counterfactual labels per background, near/far access, one fixed uptrained
checkpoint. This is a full-attention development diagnostic. No PPR router,
training, sealed confirmation or task-accuracy cutoff was used.

Within the artificial full-attention-with-sinks configuration, the positional
policy contributes to the far-phrase failures. Changing only the sink query
position from `min(p,127)+4` to `p+4`
recovers6/8 phrase answers, matching removal of sinks, while retaining the
original nonzero frozen keys and values. The intervention applies during context
encoding and readout; this study does not identify which timing is responsible.

## All task outcomes

Far-evidence unrestricted generated-answer accuracy, strict and normalized scores
identical, eight examples per task but only four independent backgrounds:

| Live condition | Colors | Phrases | Code lookup |
|---|---:|---:|---:|
| Original clamped frozen KV |8/8|0/8|0/8|
| Same keys, zero sink values |6/8|6/8|0/8|
| Original KV, unclamped sink positions |8/8|6/8|1/8|
| Sinks off |8/8|6/8|1/8|

Forced-choice accuracy and gold canonical sequence NLL (lower is better):

| Live condition | Color choice / NLL | Phrase choice / NLL | Code choice / NLL |
|---|---:|---:|---:|
| Original |8/8 /1.140|8/8 /3.698|5/8 /4.568|
| Zero values |8/8 /2.567|8/8 /2.855|7/8 /9.152|
| Unclamped positions |8/8 /1.067|8/8 /1.936|5/8 /4.492|
| Off |8/8 /1.202|8/8 /1.972|5/8 /4.352|

Canonical NLL scores the complete specified answer plus newline, rather than all
acceptable surface forms. Code choice improvement with zero values alongside
worse NLL/free generation illustrates why the three endpoints must stay together.
Near-copy unrestricted generation is 24/24 for original, unclamped and off; zero
values achieves 23/24, missing one phrase answer.

Generated accuracy uses the frozen whole-answer rule. One zero-value color miss
contains the correct color inside an extra sentence; the other reaches the
16-token cap before giving the answer. These are readout failures under that
rule, not proof that the underlying color fact was lost. In contrast, a code
example returns the intermediate alias under all four conditions. Raw outputs
and the NLL changes remain available; no endpoint was relaxed after seeing them.

## The primary endpoint did not support zeroing values as a general repair

The registered primary comparison is far gold sequence NLL, zero values minus
original, equally weighting the three task families and clustering labels within
backgrounds. It is **+1.723 nats**, exploratory paired-background95% interval
**[+1.497,+1.926]**. Positive is worse. Token-normalized NLL also worsens:
+0.582 nats/token [+.513,+.655]. Phrase NLL improves by 0.843 nats, but color
and code worsen by 1.427 and 4.584 nats. The positive first-example result was
therefore not a general result; its explicitly preliminary report is preserved.

The prespecified secondary unclamped-position comparison improves pooled far
NLL by 0.637 nats, interval[-.728,-.564], and generated accuracy by 29.17 percentage
points [20.83,41.67]. Sinks off gives similar aggregate changes: NLL-.626
[-.761,-.503] and accuracy+29.17 points. These small-development-set intervals
are conditional on one checkpoint, not independent training-seed replication.
Matching accuracy totals do not establish that unclamped and off are equivalent.

## What the attention measurements establish

Final-question-token attention mass, averaged over heads/layers inside each
example before aggregation across backgrounds:

| Condition | Far phrase sink mass | Fact-token mass | Answer-token mass |
|---|---:|---:|---:|
| Original |28.04%|4.476%|0.965%|
| Zero values |33.77%|5.754%|1.538%|
| Unclamped |26.50%|4.953%|1.276%|
| Off |0%|5.011%|1.405%|

The sink-value contribution is nonzero in the original configuration; its mean
headwise norm for the far phrase final query is 0.559, versus 0.401 with unclamped
positions and exactly 0 with zero values/off. These norms describe contributions,
not an isolated causal share of the final answer effect.

Zeroing values preserves identical first-layer attention mass (maximum
original/zero-value difference exactly 0 across all cases), yet later attention
changes because the altered values change hidden states and subsequent Q/K.
Thus “more sink mass means more harm” is insufficient: phrase answers recover
with zero values even while average sink mass increases. The value pathway
matters for this task, but zeroing it hurts other tasks and retains competition.
The positional intervention implicates the clamp while preserving nonzero KV;
it does not prove that sinks are intrinsically harmful or that one positional
policy is universally optimal.

## Validation, limits and research decision

All 13 startup regression tests passed. The original/off cases reproduce all 96
archived generated-token sequences and all canonical candidate scores exactly
(maximum log-probability difference 0). All recorded attention outputs reconstruct
within the frozen combined absolute/relative tolerance 1e-4; maximum absolute
error 0.000200748 is within that combined bound. These checks support execution
consistency; they are not scientific confirmation of a retrieval hypothesis.

The packaging-only failure in r1/job 14395 remains preserved: 10 allocated seconds,
no measured cases. The sole recovery r2 uses unchanged conditions/endpoints.
StageA cumulative GPU allocation is 12,115 seconds (3h 21m 55s) including that
failure, within its original 12-hour pool. Confirmation remains untouched.

This does not establish any PPR-specific advantage or a sink failure in SWA.
Code lookup remains weak in the legitimate full-attention/no-sink control, so
its failure cannot be assigned solely to routing. Establish a competent strong
direct-retrieval reference. Primary direct/one-hop/PPR comparisons must retain
the same SWA backbone and original frozen sinks, including their trained
positional policy, through context construction and cached decoding. Compare
SWA with and without sinks as a separately labelled diagnostic. Do not select
zero values, unclamped positions or sinks off for SWA from the completed
full-attention results. No new run is launched by this report.

Evidence: `artifacts/ppr-sink-mechanism-20261109-r2/REPORT.json`, `REPORT.md`,
`results/scores.jsonl`, `LAYER-HEAD-MEASUREMENTS.csv`, per-case hashed traces,
and the immutable protocol/source archive. Historical releases are unchanged.

Client verification also downloaded and SHA-checked all 192 traces, recomputed
raw-answer scores/NLL and reproduced the primary paired-background contrast.
The saved traces contain 5,077 observed query positions per layer. See
`CLIENT-VERIFICATION.json` and `MECHANISM.png`/`.pdf` in the evidence root.
