# Semantic-fact writer uptraining

Authorized31 October2026 from the annotated staged training proposal. Experiment: semantic-memory-qwen05-20261031-r1. Parent: completed2048-step Qwen2.5-0.5B block checkpoint selected on validation. The parent runs and prior experiments are unchanged.

## Architecture

A new SemanticMemoryLM encodes each128-token source block independently with frozen pretrained layer projections. A learned FactWriter per layer uses three learned attention queries per query head over that block's keys/values, followed by per-slot key/value matrices initialized to identity. These produce3 query-independent content slots per block; the zero-valued null sink is retained. A fixed threefold uniform-mean writer is the matched-slot control. Both can train the same affine null and role biases. This pilot does not assign human-interpretable meanings to individual slots.

Source features are computed without gradients, but the learned pooling and projection operations run WITH gradients. The frozen reader consumes their tensors without detachment. Query state starts at position0 with an EMPTY physical cache; no source text, answer, question, supporting-fact mask or canonical-label text enters the writer. Long streams concatenate independently written block slots; writer gradients remain attached across intervening blocks. Decoder query positions are separate from source positions. This is an explicit block-encoder memory experiment, not yet a faithful arbitrary continuous physical-cache eviction implementation.

## Data and objective

Procedural, reproducible semantic episodes contain two fictional people, each with employer, joining year and home-city facts. Canonical statements supervise reconstruction; multiple questions supervise answers. Shared value distributions but disjoint person partitions:128 train,64 validation,64 test names. Validation/test source and question wordings are held out. Counterfactual episodes swap the two people's values while keeping questions fixed. Distractor documents cannot contain either target person's name. Writer input is source only.

Each update reconstructs all six canonical facts and answers one relation for both people; relations cycle. Multi-token full-vocabulary CE is applied only to answer/reconstruction targets. The reconstruction coefficient is1 in the fact-writing stage,.5 for paraphrase,.25 for streaming. This is a controlled synthetic semantic pilot, not broad natural-document QA; negation and temporal updates are future dataset extensions.

## Stages and controls

1.128 updates: frozen backbone, direct fact reconstruction plus QA.
2.128 updates: source paraphrases and varied training questions; frozen backbone.
3.128 updates:1/3/7/15 unrelated documents, target placement varied; frozen backbone.
4.Optional128 joint updates only if stage3 held-out four-choice accuracy>=50% and at least10 percentage points above disabled-memory accuracy. The small24-question validation gate is preliminary, not a statistical guarantee.

AdamW memory LR3e-4; later backbone LR1e-5; clip1. Source encoder remains no-grad even in joint stage, while writer and decoder are trained. Joint stage adds ordinary256-token LM examples. Before/after-joint base LM CE uses the same512 validation targets, with target hashes, and should not be interpreted as full language-model evaluation.

Primary comparison uses both arms' FROZEN384 checkpoints, even if one later qualifies for joint training. Joint512 results are separate. A failed competence gate explicitly skips joint training; it does not count as completion of512 updates. Checkpoints every32 contain model/optimizer/step/identity; source/data generation is deterministic per step. Exact model roundtrip and frozen-backbone identity are verified. No dropout or random data cursor needs restoration for resume.

## Evaluation

16 held-out documents x2 counterfactual versions x3 relations =96 forced-choice questions per stream length, with4 candidates including the swapped answer. Candidate answer NLL is length-normalized; chance25%. Memory-enabled, disabled-memory, and full-source controls use identical questions/answers. Test0/3/15/63/127 distractor documents; sources can occupy more than one128-token block, so token distances must not be equated to document counts. Saved per-question records permit paired analysis. This initial evaluation measures forced-choice QA and target NLL, not unrestricted generative exact match. The growing bank does not have a fixed total-state budget.

## Execution

18 local checks (including an additional isolated answer-CE optimizer test) and17 frozen-release Slurm preparation checks passed, covering split/counterfactual consistency, frozen-feature/writer gradients, empty physical cache, gradient to earlier stream slots, fixed-mean arithmetic, model checkpoint parity and original block-memory tests.

The first gate219033 failed before batch startup on comp015 with signal53, cancelling its dependents. No training output was written by that attempt. jobs-attempt1.tsv preserves those identities. Recovery excludes comp005/007/008/013/015/016; gate is placed on previously working comp003. Current jobs.tsv is authoritative: gate219040; learned219041; mean219042; primary evaluations219043/219044; conditional joint evaluations219045/219046. Preparation219032 was reused after success. All source/runtime files are frozen and hashed in the release. GPU gate performs two real updates, verifies writer gradients, finite losses, unchanged backbone and exact model checkpoint reload before allowing training.

Recovered gate219040 completed successfully in87 seconds on comp003. Both real Qwen updates had finite QA/fact losses and nonzero gradients for every writer parameter; frozen backbone equality and exact model checkpoint roundtrip passed. Peak allocated GPU memory2,122,775,552bytes. Main learned/mean allocations219041/219042 subsequently started; allocation alone does not establish optimizer progress.
