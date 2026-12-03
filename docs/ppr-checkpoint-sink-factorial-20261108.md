# Checkpoint x frozen-sink diagnostic — 8 November 2026

User explicitly requested scheduling this2x2 on MOHESR. New immutable root:
`ppr-checkpoint-sink-factorial-20261108-r1`. Freeze before outcomes. This is a
diagnostic of the already observed long-context gap, not a PPR efficacy test,
new task qualification, or confirmation-set evaluation.

## Fixed comparison

| Weight state | Sinks off | Sinks on |
|---|---|---|
| Original pretrained Qwen2.5-0.5B | pretrained_off | pretrained_on |
| Existing wider-SWA-uptrained checkpoint, seed1729 | uptrained_off | uptrained_on |

Use the verified original pretrained asset at revision
060db6499f32faf8b98477b0a26969ef7d8b9987 and the SAME uptrained checkpoint from
the preceding independent audit. Copy all shared weights into the audited HF
Qwen/SDPA/cache implementation. Verify that only q/k/v/o attention projection
weights/biases differ between pretrained and uptrained states; non-attention
backbone parameters must be identical. This is one checkpoint pair, not multiple
training-seed replicates. Uptraining here was the wider-SWA pilot, not PPR training.

Sinks-on uses the identical original four frozen nonzero KV slots captured
BEFORE uptraining. Do NOT recapture them for either weight state. Same sink
coordinate policy: query=min(position,127)+4; keys0..3. Sinks-off removes only
those four slots, preserving all real-token positions and visibility. Use the
audited SDPA adapter in both conditions (prefixes=None when off), FP32, math SDPA,
TF32 off, deterministic inference and full attention. No new learned parameters.

Evaluate ALL48 archived near/far inputs from
`ppr-clean-readout-20261106-r1`:3 families x4 backgrounds x2 labels x2 access
conditions. Every arm receives byte-identical token inputs and canonical targets.
Total192 cases. Near means adding a near copy while retaining distant evidence;
it is not a pure relocation or distance-only causal intervention. No new prompts,
templates, examples, answer candidates or backgrounds; this reuses development
evidence and cannot count as fresh scientific confirmation. Sealed confirmation
remains ungenerated and unevaluated.

Cell order: uptrained_on, uptrained_off, pretrained_off, pretrained_on. Load each
weight state once, then toggle sink presence; begin a new cache for every input.
Record all arms regardless of accuracy. Reproduce uptrained_on against the prior
independent HF results on every case, recording discrepancies without an
accuracy-based stop. Preserve all older outcomes and sources.

## Endpoints and interpretation

Retain the frozen readout: unrestricted greedy generation <=16 tokens, up to2
leading blank lines, newline/EOS termination, no candidate/logit restrictions.
Report normalized whole-answer accuracy AND strict accuracy, eight-choice
canonical sequence accuracy, gold sequence/token NLL, truncation and intermediate
alias outputs, raw tokens/text, first gold-token rank and first-token NLL. Accepted
normalization is still outer whitespace/case, one terminal period, one matching
outer quote pair. Canonical NLL includes literal value+newline and is not the
marginal probability of all acceptable spellings.

One primary diagnostic contrast is the interaction on FAR generated accuracy:

    (uptrained_on - uptrained_off) - (pretrained_on - pretrained_off).

Also report both within-weight sink effects, both within-sink uptraining effects,
the near-copy versions of these contrasts, per-family cells and all NLL/choice
outcomes. Positive accuracy effects mean better; positive NLL effects mean worse.
An interaction can average over task-specific differences, so the full table must
remain visible. No75% task cutoff, success-only cell selection, model shopping,
prompt retuning, training, or automatic PPR continuation occurs in this diagnostic.

Compute paired label means WITHIN backgrounds, then equal task-family means.
Exploratory95% intervals resample the entire paired background within each family,
keeping labels, all four arms and both access conditions together. There are12
backgrounds (four/family) and one adaptation seed. Do not bootstrap192 forwards
as independent examples or claim a general uptraining effect from one checkpoint.

The factorial can identify effects of the stated weight/sink interventions on
these inputs. It cannot by itself distinguish every attention/representation
mechanism, generalize to other models/domains, validate sparse routing, or show
PPR value. The original task/readout screens remain failed under their protocols.

## Budget, provenance and stop rules

MOHESR A100-MIG, Slurm main, one GPU, at most3 GPU-hours total including setup,
tests, all model loads, prefill, historical-key attention, canonical scoring,
generation and reporting. Charge to original12-hour StageA pool;5,016 seconds
were already used. One execution-fault recovery may use only the remaining
diagnostic budget, in a new immutable attempt root. Numeric/text replay differences
are reported outcomes; nonfinite values, changed sources/assets, missing weights
or cases are execution failures. Budget exhaustion preserves an incomplete,
inconclusive result. No threshold changes to convert a failure into success.

Record model/shared-state/prefix hashes before and after each weight block,
allowed projection changes, source and parent hashes, exact input hashes, runtime
versions, peak allocated/reserved GPU memory, per-case time, raw outputs and
canonical scores. Existing HF reference implementation must match the frozen
audited source. The ordinary-HF bridge and nonzero-sink formula/cache tests run
before scoring. Numerical checks concern implementation, not scientific efficacy.
All historical KV stays resident; no bounded-memory or optimized-serving claim.
