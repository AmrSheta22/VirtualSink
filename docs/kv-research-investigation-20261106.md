# Learned full-valued KV prefixes: investigation registry, version 1

Registered 6 November 2026, Africa/Cairo. This registry supersedes informal descriptions of this project, not frozen historical protocols. Read `research-audit-20261106.md` first. Versioned bug-fix roots are `kv-research-rigor-20261106-v1` and `-v2`; existing scaled study remains `pythia-kv-scale-20261106` and is not modified.

## Completion update — 8 November 2026

The scaled study is now complete: all 18 training candidates, 72 development evaluations and 280 confirmation evaluations finished. Independent raw-loss reconstruction, all 21 frozen source files, 84 assets, checkpoint/resume states, data orders and selection-before-test chronology passed verification. The separate finite-aware GPU audit passed the cached-HF gate for every candidate; three mixed-path diagnostic failures remain visible.

On Pythia-410M under the exact scaled-study identity below, selected joint KV scored post-eviction PPL **13.439782**, values-only **13.449655**, natural StreamingLLM **13.602625**. Joint and values improve by **1.1971%** and **1.1246%** respectively; all-region gains are **1.2691%** and **1.1920%**. Joint is the empirical winner. These are modest within-model/corpus quality gains, not proof of eviction-specific mechanism, cross-model generality or practical serving advantage.

The selected value rate was **1e-3 for both architectures**, determined only on development. Every confirmation endpoint and all candidates were preserved. Read `artifacts/pythia-kv-scale-20261106/FINAL-RESULTS.md`, `independent-confirmation.json`, `final-verification-index.json` and the updated evidence ledger. Earlier dated running-status descriptions in this registry are historical snapshots, not current status.

The focused same-target cache-intervention plan remains unlaunched. Current confirmation monitoring can stop after this verified report; the next experiment requires a separately frozen implementation and manifest before execution.

## Scientific question and decision standard

Does learning a shared four-slot full-valued KV prefix provide a reproducible, useful quality/resource improvement over natural first-four-token StreamingLLM? Separate general calibration from reduced loss under a specified cache intervention. A static shared prefix cannot itself write new facts from the current stream. Frozen same-content KV and retained-prefix caching are equivalent under identical visibility, RoPE, values, scaling and normalization. Earlier allocator fragmentation findings did not generalize; they are not a motivation or claimed benefit here.

Joint KV is the empirical winner of the completed Pythia factorial. Values-only is simpler and has cleaner original numerical qualification. Neither historical gain establishes practical usefulness. The historical Qwen query-conditioned **zero-value** sink studies are separate architectures, checkpoints, objectives and corpora; no Pythia result is to be labeled a Qwen result.

The new practical threshold is prospectively **at least 0.5% lower all-region PPL** than natural StreamingLLM, including startup/reset positions, with no more than 2% median end-to-end latency or total resident-memory overhead in a matched backend. These are decision thresholds, not claims that a 0.49% benefit is scientifically zero. Also report the full quality/cost Pareto curve and uncertainty. These thresholds DO NOT change the current scaled study's endpoints, LR selection or original success criteria; they apply to subsequent practical decisions.

## Evidence ledger and interpretation

Machine-readable ledger: `artifacts/kv-research-rigor-20261106-v2/evidence-ledger.json`. It embeds the nine final checkpoint hashes/outcomes and explicitly records model, initialization, cache, positions, decoder, corpus and objective. Exact model asset SHA is included for Pythia. Historical Qwen0.5 checkpoint digest resolution is marked incomplete and blocks pooling/reuse, not silently filled in.

| Study (identity below) | Natural prefix | Frozen KV | Values-only | Joint KV | Status |
|---|---:|---:|---:|---:|---|
| Pythia factorial F | 15.393167 | 15.448804 | 15.363084 | 15.354304 | Complete, independent reconstruction; original all-gates-passed FALSE |
| Scaled Pythia S | pending | pending | pending | pending | Running; no confirmation conclusion |

F: EleutherAI Pythia-410M FP32; exact backbone SHA `3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b`; final256 per-seed checkpoints in ledger; shared original parallel-captured training-only four-token whitespace KV SHA `bfd6c9669f1fd6980e74c276210c49658d3d98badece0fedacf9b1e6185996ae`. Four virtual slots, 1020 recent, 1024 saved /1025 transient, fixed virtual RoPE0â€“3/cache-relative query and recent. Frozen archived PrefixKVDecoder; natural control archived NeoXDecoder with real first-four tokens and joint normalization. Twelve PG19 test books unused in earlier campaign; reset per book, 16384 predictions. Full-block next-token CE, frozen backbone/inactive KV, no auxiliary, 256 updates/1048576 input tokens, LR1e-4 warmup25/cosine, three paired order seeds. Primary target positions1024:16384. Joint1729 mixed CE and keys1730 mixed maxlogit originally failed; diagnostic continuation retained both after exact cached-HF/repeatability checks. Their original failures remain failures. Joint improves 0.2525%, values 0.1954% versus natural; extra joint benefit over values is 0.0571%, exploratory interval crosses zero. Tokens are not independent replicates.

S: Same model, initializer, backbone freeze, decoder, positions and cache as F. Final1024 checkpoints, 4194304 unique input tokens, full-block CE/noaux, three seeds, values-only/joint x value peaks1e-4/3e-4/1e-3, joint key peak1e-4, warmup100/cosine. Four new PG19 validation development books select LR; twenty new PG19 test books provide confirmation, cache reset per book/16384 predictions. Exact assets, checkpoint/source hashes and targets are in study prepared/identity files. Scaling changes data pool/order/schedule and duration together, not duration alone.

As of 6Nov20:42 Cairo: eight S candidates completed, four running, six queued. All eight stored cached and mixed flags pass; all observed update logs have unique sequential steps. Selection absent and confirmation empty. These flags are the original runner's records; the finite-aware audit is a separate required check. Interim packed validation is monitoring only. Prior ETA remains late7Novâ€“morning8Nov subject GPU/queue availability; do not invent queue ETA.

Qwen studies remain separate ledger entries: Qwen2.5-0.5B attention-uptrained step1000 zero-value query sink on WikiText/512 physical cache/absolute RoPE/full-block CE plus anti-collapse; Qwen2.5-1.5B matched best-step975 checkpoints, same WikiText article cohort/512 physical cache with absolute FIFO and rebased prefix controls. The 1.5B zero-value replication was negative. Neither is a full-valued Pythia prefix experiment.

## Reproduced operational and validation defects

Historical bytes and reproduction evidence are preserved under `artifacts/kv-research-rigor-20261106-v1` (including original runner). No running source was edited.

1. Actual train-function AST with mocked model/GPU collaborators, completed-step resume: original raises UnboundLocalError on `loss` before oracle. Fix: conditional locals initialized safely, cleanup safe, qualification extracted as an independent `qualify` mode that takes no optimizer steps. Regression executes actual patched train AST at step1024, checks qualification reached and optimizer.step not called.
2. Exact original max expressions with NaN parallel logits record [0,0,0] and incorrectly pass mixed limits. Fix: finite cached/parallel logits, valid nonzero finite denominator and finite scalar errors required before max accumulation. Finite-case FP32 arithmetic and thresholds unchanged. NaN/positive and negative Inf, both input sides, zero denominator and finite arithmetic tested. Nonfinite qualification is a validation execution failure, not a scientific optimizer divergence.
3. Append after restoring step64 with records1..100 duplicates65..100. Fix: reconcile to complete canonical1..restored_step before appending. Save original byte-identical log and SHA-named reconciliation record, list replayed updates separately; exact duplicates collapse, conflicting retained-prefix duplicates/missing steps block recovery. Truncated final row is recoverable only with a complete checkpoint-aligned prefix. Regression writes and replays logs, checks exact archive bytes and unique canonical update sequence.

`hpc/run_kv_scale.py`, new `hpc/kv_scale_recovery.py`, `tests/test_kv_scale_recovery.py` implement the correction. `qualify` writes timestamped attempt records, retains failures, reads final.pt without changing it, and preserves mixed false flags. It expects qualification-input.json generated by the corrected trainer; do not inject it into an old frozen release or blindly resume an old checkpoint with a new source identity. Historical checkpoints are checked by the separate read-only auditor instead.

Pinned compatibility: CPU job234889 on v1 and234891 on v2 passed22 tests and imported patched runner with PyTorch1.12.1+cu113/Transformers4.33.3. No generic modern local Transformers result substitutes for this. These are control-flow/CPU checks, not GPU training-resume equivalence claims. Additional read-only GPU job234892 waits for the original training array, verifies final/resume tensors and ordered finite logs, then runs finite-aware independent cached-HF/mixed diagnostics for all18 outcomes. It never rewrites original qualification, checkpoints, selection or data. Source manifests/provenance distinguish the two releases. No retroactive gate relabeling.

## Finish the current confirmation without endpoint changes

The original DAG234151â€“234156 remains authoritative. Complete all18 outcomes, eligible72 development cells, immutable development-only LR selection, and exact160â€“280 selected confirmation cells. Preserve scientific divergences and all mixed diagnostic flags. No winner from packed validation. No test-loss reading before selection, no choosing a new rate/checkpoint after test, no omission of failed seeds.

Use independent `hpc/verify_kv_scale_confirmation.py` on a compact evidence mirror: reconstruct development selection and all-region token-mean CE then exponentiate, common identities/targets, finite16384 loss arrays/SHAs, unique1024 updates, clipping and original numerical flags. Independently rehash source/assets/checkpoint tensor states and verify selected timestamp/Slurm execution chronology before any final VERIFIED label. New checkpoint audit is required as well. Crossed resampling of paired training seeds and whole documents, not tokens; report95% and97.5% intervals for two co-primary contrasts, all seeds/books and wins. Three seeds remain weak seed-uncertainty estimation. Fresh-to-campaign is not known absent from pretraining.

Final report must contain selected/base-rate versus natural/frozen, joint-versus-values, all/pre/post/beyond10windows, full LR development outcomes, numerical flags, gradients/clipping, actual used LRs, source/provenance and run/queue times. A negative or practically negligible finding is a valid endpoint. Do not expand training merely to recover a preferred positive result.

## One focused next experiment

See `docs/kv-cache-intervention-plan-v1-20261106.md`. It is a bounded, same-target cache-intervention diagnostic using existing selected checkpoints after S finishes, not another open-ended LR search. It has explicit quality/cost thresholds, initialization controls and a stop rule. Objective alignment/residual parameterization/cross-model confirmation are gated subsequent stages, not simultaneous confounded changes or authorized interim outcome selection.

The existing monitor must continue the frozen S study plus finite-aware audit, independent confirmation and final ledger. Do not delete on execution failure or stop at the current partial status. After final reporting, decide the gated follow-up from its registered rule; no extra benchmarks to search for a favorable outcome.
