# Cumulative evicted-key mean with frozen first-token values

User authorized a streaming-mean key experiment on the same article and explicitly requested BOTH first-token value sources. New remote root `/cluster/users/alex116u1/data/pythia-mean-evicted-kv-20261030`; local artifacts `artifacts/pythia-mean-evicted-kv-20261030`. Authoritative jobs.tsv: evaluation array218791 indices0/1 = training_value/test_value, maximum concurrency2, pinned comp003; dependent afterany CPU report218792. Existing jobs, environments and old results are untouched. Use Bibalex HPC skill and hpc/bibalex_remote.py.

## Exact policy

Untouched pretrained Pythia410M FP32 backbone, no optimization or parameter training. Four virtual slots per layer/head and1020 physical recent tokens, total1024 saved,1025 transient. Standard joint softmax/scaling; raw virtual keys get RoPE at0–3. The four slots preserve the previous cache budget, rather than introducing a one-slot budget change.

Both policies initialize keys with the exact corrected sequential TRAINING-prefix raw keys (fit checkpoint SHA c2eb8ca36cf3f763c1fb31ac9f21e4f071979bab57c74cf566f610155de2230c). Until the first physical eviction, keys stay at that initialization. After each prediction, collect keys actually evicted from that policy's own physical cache, BEFORE RoPE. Maintain per-layer/head float64 coordinate sums and one cumulative token count; cast the sum/count to FP32 and copy the same raw mean into all four virtual key slots. This is a cumulative mean of ALL evicted keys, not an exponential moving average or the mean of the current window. Updates affect only later predictions. First eviction after real prediction1021; first prediction using a mean1022. No future tokens or target losses enter the update.

Values are copied once and remain unchanged, with the same first-token value repeated across all four slots:

- Index0 training_value: first token of the original training prefix (token15971, two CRLF line breaks), using the original captured training-prefix first-slot value.
- Index1 test_value: first token of this article (`ST`, token1267), captured sequentially from the original model with empty cache BEFORE installing virtual memory. Capturing the current first token is causal. It is replayed normally during scoring; the article target sequence is unchanged.

The tested vectors are each layer's contextual projected raw keys/values, not embeddings. Mean keys come from the evolving policy-specific hidden states, so the two policies can have different key trajectories. Float64 running sums add roughly192KiB of state beyond the fixed KV vectors; computation and extra memory should be included when discussing practicality. The sum does not grow with stream length. This policy is not claimed equivalent to physical-prefix StreamingLLM.

## Gates and measurement

A local deterministic unit test verifies cumulative means versus direct averaging across irregular chunks. Each GPU task independently validates1536 predictions through eviction against pinned official Hugging Face raw-key shifting, using independent cache trimming and cumulative-key sums; unchanged logit atol.003/rtol.0001 and target CE error<.003. Checks accumulated counts/keys and that virtual values never change. Both keys and counters are reset to their initial state after validation, before full scoring.

Same complete first PG19 book000:62581 input IDs /62580 scored predictions; no injected BOS/EOS or cross-book targets. Original assets/source, exact token stream and all six existing captured/fixed/natural/FIFO/trained/zero-value reference identity/complete/loss hashes are pinned in manifest.json. Old400k aggregate17.8 PPL is NOT the article-matched comparison. Article matched post-1024 references: natural11.60626, captured frozen11.61949, FIFO64.89665, original trained11.60159, zero-value17.12515.

Per-policy outputs: identity.json, initial.pt, validation.json, progress.json/status.json, complete.json/losses.npy and final-key-means.pt. Progress includes count, elapsed scoring, seconds/prediction, evicted count and attention usage. Report verifies two complete finite62580 arrays, identities/oracles/frozen values and per-region CE aggregates; root REPORT.md/statistics.json or INCOMPLETE.json. Regions: first1020, post zero-based1024 onward, beyond10240, last16384. Compute PPL as exp(mean CE). Report one previously inspected book and no-training scope; improvements do not establish cross-corpus significance. Runtime prior ~1hour per article plus validation and extra online-update overhead; actual allocation may serialize despite concurrency2, and queue waits are unknown.

Monitor read-only every3hours under the user's existing update preference. Do not change/cancel/resubmit jobs or environments, and do not restart previous intentional cancellations. Report gate failures honestly. Require both policies before final comparison, independently verify aggregates and copy small reports locally; stop the monitor after reporting completion or terminal blocking failure. Other campaigns and monitors are separate.

Submission verified30October: array218791 and report218792 are Priority/Dependency queued respectively. Inspected logs more than20seconds after submission: no application logs exist yet, so execution and oracle success are not claimed. Three-hour heartbeat `pythia-mean-evicted-key-frozen-value-results` is active for this chat. Local cumulative-mean test passed.


## Final outcome and scheduling diagnosis

Both tasks completed31October on comp003, serialized: training_value01:03–02:14 (allocation1h11m20), test_value02:14–03:22 (1h08m23). Report completed03:23 Cairo. Queue delays10h09m and11h20m were prolonged by the unnecessary comp003-only request; other idle nodes were ineligible. No resubmission needed. All62580 loss values and aggregates independently checked. Both1536-token oracles had zero logit/CE/key errors and values stayed frozen. Post PPL65.19055/65.24005 versus FIFO64.89665 and natural StreamingLLM11.60626. Full-article attention mass0.8186%/0.6160%, not post-only. Local FINAL-RESULTS.md and independent-verification.json contain details. Monitor deleted after completion; unrelated jobs unchanged.
