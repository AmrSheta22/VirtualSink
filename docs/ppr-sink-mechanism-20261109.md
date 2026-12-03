# Frozen-sink mechanism measurements — 9 November 2026

User requested measurement and reporting of the proposed mechanisms. New immutable
root `ppr-sink-mechanism-20261109-r2`; MOHESR, no training, no PPR routing. Freeze
before outcomes. Preserve the completed factorial and all historical negative
results. This is a mechanism diagnostic on reused development inputs, not sealed
confirmation and not a proof about PPR.
Attempt r1/job14395 passed12 tests but failed one regression import because its
archived report module was omitted from the package/PYTHONPATH. No measurements
ran. Preserve r1 and its logs; r2 includes that exact audited dependency. This is
the single allowed execution recovery. Charge10 seconds to the same budget,
leaving10,790 seconds (2h59m50s), with scientific conditions/tolerances unchanged.

## Fixed conditions and scope

Use the SAME seed1729 wider-SWA-uptrained Qwen2.5-0.5B weights, same original
frozen KV tensors, and all48 archived near/far cases (12 backgrounds,3 task
families,2 labels/background,2 access conditions). Four live conditions:

1. `clamped`: original nonzero KV, query sink position=min(p,127)+4.
2. `zero_value`: identical frozen keys/position policy; sink VALUES replaced by
   zeros only when computing attention, never mutating original buffers.
3. `absolute`: original nonzero KV, sink query position=p+4 without clamping.
4. `off`: remove virtual slots entirely; physical KV/positions unchanged.

Real-token RoPE remains at positions0..N-1 in every condition. Frozen sink keys
are rotated at0..3. Absolute is a diagnostic alternative, not presumed correct;
RoPE does not guarantee monotone attenuation with distance. No other position,
gate, model, alpha, prompt or generation setting is swept. All192 cases run.
Only the uptrained checkpoint is studied because the factorial identified the
largest phrase harm there; this is an explicitly selected development diagnostic,
not another independent training replicate. Pretrained behavior is not inferred.

Use the same HF transformer/cache/math-SDPA FP32 implementation, extended only
for the prespecified sink interventions and observational recording. Compare
clamped/off logits against the audited implementation in small-model tests, and
replay their48 archived generated outputs and canonical scores per condition.
No75% task gate applies. Report all discrepancies and all task families.

## Measurements

For EVERY layer/head at EVERY question query and each actually processed greedy
generation token, reconstruct causal attention weights on the SAME Q/K/V used
by SDPA. Candidate-score teacher-forcing calls are not instrumented. Save compact
head/query traces; never retain all8K-by8K matrices.

Measure sink mass, physical-token mass, attention to exact relation/value fact
tokens, answer tokens, and the two original evidence blocks. For near-copy inputs,
record original-far and added-near facts/answers separately and their UNION.
Derive near-copy token boundaries from tokenizer character offsets in the exact
concatenated records, checking the actual inserted token IDs. Do not silently
count only distant evidence or double count token sets that overlap.

Record conditional-on-real evidence mass as well as its actual joint-softmax
mass. This separates dilution by sink mass from changes in the real-token ranking.
At a fixed state the attention output decomposes as

    o = real_mass * o_real_conditional + o_sink_contribution.

Record headwise norms of the actual sink-value contribution, the removed real
contribution `(1-real_mass)*o_real_conditional`, and conditional/final outputs.
Reconstruct the actual SDPA output and record maximum error/combined-tolerance
agreement (atol=rtol=1e-4). Zero-value output contributes exactly zero from sink
values but retains their denominator effect. Store matched-state clamped and
absolute sink masses computed using identical current Q/K/V; these are SHADOW
comparisons, not live-trajectory outcomes. Off has actual sink mass0.

Zero-value/clamped live trajectories may differ after layer0: different values
alter later hidden states, Q/K and attention distributions. Verify layer0 masses
match on identical inputs, and do not claim later live sink mass stays fixed.
Similarly, shadow positional mass changes are local comparisons; only the full
absolute-position intervention measures the eventual answer effect.
The live interventions act during context construction as well as question and
answer processing. Detailed traces cover question/generation queries, not every
historical context token. They cannot uniquely separate context-encoding harm
from readout-time harm; that would need separately registered timing interventions.

Report question-wide and final-question-token statistics, generation separately,
and layer/head tables. Aggregate heads and query tokens WITHIN each example;
then labels and near/far comparisons WITHIN background. Backgrounds, not heads,
layers, tokens or192 forwards, are independent sampling units. Retain12 backgrounds,
four/family and one existing adaptation seed; intervals are exploratory and
conditional on that checkpoint, with equal task-family weights.

## Endpoints, inference and limits

Keep the frozen16-token unrestricted generation, up to2 leading blanks, newline
or EOS termination, normalized and strict whole-answer scores, all8 canonical
candidate sequence scores, gold sequence/token NLL and truncation. Canonical NLL
is literal value+newline, not total probability of all accepted surface forms.
Primary causal diagnostic contrast: FAR gold sequence NLL, zero_value minus
clamped. Also report generated/strict/choice changes for zero_value, absolute and
off relative to clamped, all per-family/near counterparts, plus measured masses.

If zeroing values helps while key competition remains, that supports harmful
value injection in this configuration. Persistent harm with zero values but
recovery off supports a contribution from competition/attenuation, without proving
a unique downstream nonlinear mechanism. Improvement under the fixed absolute
policy implicates the clamped policy, not a general superiority theorem. Attention
mass alone is association; pair it with the live interventions and NLL/output
effects. Recovered evidence mass is not proof of correct multi-hop reasoning.

## Budget and provenance

At most3 GPU-hours TOTAL, charged to the original12-hour StageA pool, with8,415
seconds already allocated. One execution-fault recovery may use ONLY remaining
diagnostic time in a fresh immutable root. No scientific thresholds or conditions
change after outcomes. Nonfinite data, source/model/prefix/input mismatch and
missing cases are execution faults. Numeric reconstruction/replay discrepancies
are recorded and limit interpretation; they are not hidden or reclassified as
accuracy failures. Budget exhaustion preserves an incomplete/inconclusive study.

Record exact input/model/prefix/engine hashes, environment, compressed per-case
traces and trace hashes, source archive and complete coverage. Build a standalone
report with mass/decomposition summaries and all intervention outcomes. No
automatic PPR run, model selection, confirmation access, bounded-memory streaming
or serving-speed claim. Historical KV remains resident throughout.
