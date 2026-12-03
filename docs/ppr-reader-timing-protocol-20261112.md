# Oracle evidence timing, fixed sinks: bounded development protocol

Frozen before new task outcomes on 2026-11-12. User-directed follow-up to the verified reader-competence factorial, Bibalex job 273683. Historical results and releases remain immutable.

## Primary question

Does exposing the same two oracle blocks at layers **8–15**, rather than **16–23**, improve unrestricted whole-answer accuracy when original remote facts are accompanied by locally repeated instructions (condition B)? This tests opportunity to integrate remote information. The primary contrast is middle-B minus reused upper-B on the frozen normalized whole-answer endpoint. A minimum useful effect is **five percentage points**, an interpretation target rather than a correctness gate. Report the absolute scores and uncertainty regardless of that target.

## Exact comparison

| Schedule | Zero-based remote layers | B/D task evaluations | Per post-prefill query remote reads |
|---|---|---:|---|
| Existing upper | 16–23 | Reuse 96 verified outcomes | Two global blocks at eight layers |
| New middle | 8–15 | Run 96 new outcomes | Same two global blocks at eight layers |

Retain B and D only, all twelve development backgrounds, three families, both labels and both fact orders: 48 new B and 48 new D. B repeats the original instructions locally with the original two distant facts oracle-retrieved. D also contains the exact same reserved-slot near-query fact copies as before. No new input, prompt, filler, evidence position, query alignment, scoring policy, candidate label or generation change is allowed. D remains a duplicated-evidence capability control, not a pure position test.

Use the exact Bibalex checkpoint SHA256 `5b0cf9a4e9466b0fc5626fa68c1ad1d865c05ba27ffcb142050559f80d30af5f` and original frozen prefix tensor SHA256 `ce65e834f82cc3feb40c9e50d442cabdb2e09e7b3ff39fbe8bfefff5ff954ac6`. SWA128 during prefill and decoding, four frozen sink slots, sink/real position rules, 32-token remote blocks, no log gate, and two unique global blocks shared across heads/groups remain fixed. Both schedules read only during question/candidate/answer processing. Context prefill has no remote reads. The kernel and Q/K/V/sink equations are unchanged; only the layer predicate gains an exclusive end layer, and the scorer's schedule assertion follows that interval.

Historical upper results come from the independently verified 192-row artifact with scores SHA256 `8e61c117de508a0acf60c5a2a8d3a97bacf27b41807f2ebb0246fef31ad8fb14`. Retain its exact 96 B/D records as hashed input. The already observed upper B whole-answer result is 0/48; upper D is 25/48 normalized and 10/48 strict. These reused outcomes are known development evidence, not sealed confirmation. No additional upper task replay is needed.

## Execution and integrity checks

1. Regression tests compare default upper logits and prefill cache tensors against the frozen old reader, and exercise all 24 layers with both schedules. Remote reads at layer 16 in the middle schedule and a missing layer-8 read must be rejected.
2. The complete-checkpoint CPU fixture for the unchanged upper default must be bit-identical to the archived original CPU fixture. Compute CPU/GPU parity and packed/cached-query parity for both the upper default and new middle oracle schedule. These synthetic checks are not task outcomes or scientific confirmation.
3. Each of the 96 inputs, intervention records and prefill-cache hashes must match its reused upper counterpart. Checkpoint and sink hashes must match before and after evaluation.
4. Observe the actual kernel remote argument in context, question, candidate and generation phases. It must contain exactly the original two blocks at every active layer and no remote argument elsewhere. Record per-phase/per-layer query counts and remote layer-block/key-vector reads.
5. Preserve the existing local token visibility proofs: every instruction/fact-copy token stays in the actual local gather for all heads/layers at every generated prediction, with static proofs through the full 16-step cap. Retain attention reconstruction checks.

Per-query remote layer-block reads are fixed at **16** (two blocks × eight layers); corresponding real remote key vectors are **512**. Actual aggregate reads can differ if a schedule changes generated length under the same newline/EOS rules. Report those measured totals separately rather than claiming equal total computation from the equal per-query budget.

## Endpoints and uncertainty

Retain unrestricted greedy generation with the original 16-token cap, newline/EOS termination and two-leading-blank handling. Report both strict whole-answer accuracy (trim/casefold) and the frozen normalized whole-answer accuracy (additionally accept one final period and matching outer quotes), eight-way forced choice, and gold sequence/token NLL. “Answer appears somewhere” cannot replace either accuracy endpoint. Quoted code values remain distinguishable from strict bare-value compliance.

Secondary comparisons: middle-D versus upper-D, D−B gap under each schedule, and the change in that gap. Report all task families and both fact orders, particularly the existing phrase-order sensitivity. Bootstrap independent backgrounds within family, averaging label/order observations within backgrounds. There are twelve reused development backgrounds and one checkpoint; no training-seed uncertainty or independent-forward replication is inferred. Confirmation remains sealed.

## Budget, stopping and interpretation

One unrestricted Bibalex GPU allocation, cap **3450 seconds (57m30s)**, fits the prior diagnostic's remaining **3459 seconds**. This includes staging, reference inference, tests, GPU startup, 96 task evaluations and reporting. Known prior campaign allocation is **19456 seconds**, excluding unreachable/unverified MOHESR job 14479. No budget reset, node inclusion/exclusion restriction or automatic extra allocation. Reuse the working node-local runtime, input staging and one-job result-return transport; no model inference on the login node.

Stop at 96 new outcomes, a hard allocation limit, or an integrity/execution error; preserve incomplete artifacts. Do not stop, add schedules or change prompts based on intermediate accuracy. Do not launch training, PPR or a sealed confirmation automatically.

- B improves materially: earlier exposure supports integration opportunity as a limiting factor. Assess D and order/family splits before generalizing.
- B remains unsuccessful while D retains local capability: the chosen earlier schedule was insufficient. The positional/representation interface remains a candidate, not an established cause.
- Both schedules change D substantially: remote intervention timing also affects the local-copy control; report that interaction rather than treating D as invariant.
- Neither outcome attributes an effect to sinks (unchanged) or establishes a PPR-specific benefit.
