# Shared-block routing and attention-budget control — 6 November 2026

The user's new “continue,” after the completed joint-normalization diagnostic,
authorizes this separate routing comparison. Previous joint results and its
failed training gate remain valid; its monitor is deleted. No optimizer updates
or held-out LM tests are added to that completed campaign.

## Fixed routing change

The prior method gave each head a separate set of up to32 scattered older
positions. The new method chooses one contiguous32-token older block SHARED by
all query heads. Each head still scores that block with its own current query,
original GQA keys and original values. There are no new projections, learned
parameters, temperatures, mixture weights or auxiliary losses.

Use the same local conditional probability band P, physical window124 and top8
local bridges per query/head. For each candidate32-token older block, sum its
two-hop probability mass through those bridges, using ALL parent probabilities
inside the block. Average those masses across heads and select the largest;
stable ties choose the oldest block. No source locations or answer labels enter
selection. The older two-hop band spans offsets124..246. Fixed32-token blocks
cover it; the last anchor overlaps the preceding block so mature queries always
read32 unique positions. Early queries read only available causal positions.
This block geometry is derived from the attention budget, not the fact positions.

Jointly normalize local, selected older and four frozen KV scores exactly once.
Same canonical NONZERO frozen4-slotKV, immutable buffers, virtual keys0..3 and
query coordinates min(position,123)+4. Same pretrained pinned Qwen0.5, FP32,
all24 layers; no training. Store T*W probabilities and chunked candidates, not
T*T or P**2. Access to older original KV remains necessary; no cache-saving or
streaming claim.

## What is budget matched

Primary budget_swa control uses the SAME split backend with local124 plus the
nearest32 older positions. This is exactly ordinary physical156 SWA (total160
with frozen slots), checked against a direct single softmax and full native Qwen.
Both this control and block routing issue identical local QK/AV matrices,32 older
QK dots and32 older value aggregations per query/head, including padding; they
also have identical numbers of valid causal physical edges at every position.
Q/K/V/O projections, frozen slots and FFN are common. Parameter/state counts do
not change. Tests compare actual base bmm shape traces and valid-edge counts.

This matches ATTENTION DOT-PRODUCT work, not total FLOPs or memory: block
selection adds sorting/gathering/probability-mass arithmetic, and older KV access
differs. A bounded single-K80 core benchmark reports native156 SWA, split156
SWA and block routing on IDENTICAL precomputed layer0 training-block Q/K/V and
frozen logits. Five alternating-order rounds x three calls per method, one
warm-up each, synchronous wall time and peak extra allocations. QKV/O/FFN and
precomputed frozen-key scoring are excluded from those timed calls. Separate
issued-dot counts include the source-value aggregation and identify the shared
precomputed frozen-key dots separately. Native SWA timing prevents claiming
split-backend overhead as a property of conventional SWA. No production speed
claim; raw samples and input tensors are archived for audit.

## Six frozen diagnostic arms

ordinary124, budget_swa156(split adjacent), wide247, prior per-head path-joint,
NEW shared-block-joint, and shared-block source-position oracle. The oracle
inserts the source record positions only at the final query within two-hop
support and is never a deployable method or answer-label control. Its candidate
count may shrink on deduplication; it is not the primary budget comparison.

Four FRESH backgrounds2503/2707/2909/3109 and keys643/877/499/983. Same distances
96/160/232/320, eight color alternatives, one-source-token counterfactuals,
near-copy and identical-across-truth missing controls. Each method272 probe
forwards:128retrieval+128near+16missing, total1632. Natural-text validation2/3
only, zero optimizer updates and no final-test evaluation. No tuning this block
selector after outcomes. Raw candidate lists/weights for truth0 and coverage,
source weights, remote joint mass and physical gate for every retrieval row.

Training gate uses the same threshold magnitudes with budget_swa156 as the
PRIMARY reference: budget/wide/block near>=.75, wide pooled160/232accuracy>=.75,
block source-color union coverage>=.50, block retrieval improvement over budget
>=.125 absolute, and two-block validation CE increase versus budget<=.02. Oracle
is explanatory only. These are new frozen comparator semantics, not a relaxation
or reinterpretation of an older gate. If failed, stop and report. If passed, a
NEW fixed12-case training release is authorized: budget156/wide247/prior-path-
joint/shared-block-joint x three paired seeds1729/2718/3141,512updates x2x512
tokens each, same attention-only FP32 optimizer/data orders, validation0..15 at
0/32/64/128/256/384/512, unused final test144..207 only at fixed512 and NEW
confirmation backgrounds. No extra arms, best-checkpoint selection or sweeps.

## Execution and verification

Root /cluster/users/alex116u1/data/swa-block-rerank-diagnostic-20261106-r1;
local artifacts/swa-block-rerank-diagnostic-20261106-r1. Use Bibalex skill and
hpc/bibalex_remote.py. Freeze source/plan/probe BEFORE GPU outcomes. Full original
frozen-decoder and joint/all-candidate-wide gates remain strict; add full native
156 equivalence gate and matched-core shape/gradient tests. Gate then six-method
array with max2 simultaneous, two hours per method. All batches source runtime.
Other-chat jobs and frozen sources/environments remain untouched. Execution
repairs require a new frozen release, preserving failures and valid outcomes.

Independent verification: python hpc/verify_block_rerank.py --collect; final
--collect --proof. Check all1632 probe forwards/1536 retrieval-near rows/96 missing
rows, finite arithmetic, qualifications, candidate contiguity/sharing/causality,
raw candidate/mass examples, canonical assets and immutable final KV, source and
result hashes, benchmark input/hash/count/sample arithmetic, and exact decision.
No giant model/optimizer checkpoint downloads. Full model logits/all-layer raw
selection inputs are not independently replayed; four backgrounds, reset512
contexts and reused corpus limit generalization. Timing is a bounded core
benchmark, not training throughput or streaming performance. Stop the monitor
after verified diagnostic failure or after any specifically authorized matched
training campaign reaches verified final results.

## Submission and measured budget overhead

Gate234885 completed6November20:38:35 Cairo oncomp006:97 tests passed, two
optional HF checks skipped. Original frozen-decoder and full-candidate joint/wide
gates passed unchanged. New split-adjacent/native156 gate passed max logit
error0.000179291 and max CE error0.000028133. Core-count and benchmark-input
arithmetic passed local independent checks; final remote proof is pending.

On the same pretrained layer0 inputs, median core wall times were native156
12.443ms, split-adjacent156 35.158ms, shared-block156 80.680ms. This prototype is
therefore slower than conventional SWA despite matching the split control's dot
products; do not describe it as equal-runtime or equal-total-FLOP. Extra peak
allocated bytes were4731392/30784000/39143424 respectively in this bounded
benchmark, not streaming KV-cache footprints. Each split method issues86144 QK
and88192 AV dots per head, plus2048 precomputed frozen-key QK dots outside the
timed region;312410112 timed-region dot-product FLOPs per input and67782 valid
physical edges per head. Raw samples and input tensors are retained.

Array234886 has indices0..5 in plan order ordinary/budget/wide/priorpath/block/
oracle, max2. At20:42:52 ordinary completed; budget was advancing160/272 oncomp010,
wide8/272 oncomp006; remaining three pending array limit. No execution failure or
training job. Monitor verify-shared-block-routing-budget follows this new root,
finishes independent verification and the exact fixed decision, and deletes
itself after the authorized work is complete. Old monitors remain deleted.

Heartbeat6November~20:59: five methods completed and independently verified with
remote proofs (1360 probe forwards). No execution failure; oracle_source was
actually advancing54/272 after138.21 probe seconds. Block routing scored6/32
at160 and4/32 at232; budget_swa scored4/32 at each. These are partial campaign
observations; final oracle diagnosis and all-six decision remain pending. The
benchmark input hashes, core-count/sample arithmetic and completed frozen KV
buffers passed independent checks. No new trial, source change or training job.

## Independently verified completion — 6 November

All six methods completed on their first attempt,20:38:57–21:06:48 Cairo
(27m51 including scheduling), without scientific execution failure. Final
--collect --proof passed all1632 probe forwards,1536 retrieval/near rows and96
missing-input rows, root benchmark hashes/count/sample arithmetic, exact frozen
KV tensors, canonical model/data/source identity and output hashes. No model
optimizer checkpoint download, optimizer update or held-out LM test evaluation.

Block routing scored6/32 at160 and4/32 at232, pooled10/64=15.625%, versus
8/64=12.5% for the matched-attention-dot-product SWA156 control. Wide247 scored
64/64=100%; source-position block oracle54/64=84.375%. At96 all methods scored
32/32 and at320 all scored4/32. All methods passed128/128 near-copy controls.
Four backgrounds per distance and only two additional correct answers do not
establish a reliable retrieval improvement or broad capability.

The new selector covered the source-color token on16/32 examples at160 and0/32
at232, pooled25%; sharing a coherent block did not solve automatic routing.
The position oracle remains a non-deployable control and does not identify a
unique cause or establish a trained-model upper bound. Validation CE was2.987335
for block versus2.986387 for budget156, delta+0.000948 on two blocks only.

The predeclared gate failed TWO conditions: source-color coverage25% versus
required>=50%, and retrieval gain3.125percentage points versus required>=12.5.
Near/wide qualification and validation guard passed. Consequently no conditional
training was launched, no selector or threshold was tuned after outcomes, and no
additional trial is scheduled. The completed monitor is deleted.

Attention-dot-product counts were matched, but measured core latency was80.680ms
for block,35.158ms for split-adjacent control and12.443ms for native SWA156 on
identical precomputed inputs in one K80 allocation. This is substantial prototype
overhead, not an equal-runtime/total-FLOP or production-speed result. Older KV
storage and streaming caches were not matched. Raw timings, tensors and their
proofs remain available. Final local artifacts are FINAL-RESULTS.md,
independent-verification.json, final-observation.json and compact evidence under
artifacts/swa-block-rerank-diagnostic-20261106-r1.
