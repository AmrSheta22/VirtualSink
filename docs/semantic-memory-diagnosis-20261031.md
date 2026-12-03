# Semantic-memory pilot diagnosis —31 October2026

## Conclusion

The end-to-end system recovers which employer/city values occur in a document much better than it associates those values with the queried person. The strongest observed failure is entity–relation–value binding. This does not prove that no binding information exists in the memory tensors: the tests cannot yet uniquely separate loss during writing from inability of the frozen reader to decode it.

Original frozen384 checkpoints were inspected without modifying their jobs, source, checkpoints or environments. Diagnostic GPU job219082 completed successfully, exit0, in5m54s allocation time (306.7s measured diagnostic computation), with168 saved observation rows. Six local scoring/semantic tests passed. Evidence: artifacts/semantic-memory-diagnosis-20261031-r1/summary.json, observations.jsonl and copies of both completed evaluations/metrics. No checkpoints were downloaded. No new training was run.

## 1. Value recovery is substantially better than binding

Original no-distractor held-out evaluation:16 documents, each with2 counterfactual versions and3 queried relations,96 questions/48 fact pairs. Candidate sets contain both people's values and two absent values. The counterfactual swaps which person has each fact while preserving the bag of values and the question.

|Relation|Learned memory chooses either person's actual value|Chooses queried person's value|Disabled memory chooses either actual value|
|---|---:|---:|---:|
|Employer|30/32|15/32|22/32|
|Home city|32/32|16/32|16/32|
|Joining year|14/32|7/32|20/32|

The learned system selects a real source city on every question, but selects the correct owner's city only half the time. Predictions change on just1/48 swaps; neither learned nor mean writer gets both members of any pair correct. This is much more specific than saying the model remembers nothing. It recovers employer/city values but largely behaves invariantly to reassignment between people; date recovery is weaker still.

A prior-cancelling binding contrast compares each pair's correct-versus-swapped answer NLL under both source versions. Positive values mean the source change moves probabilities in the correct binding direction. Learned memory is positive on23/48 pairs, with mean0.01074 nats/token; full source is positive on43/48, mean0.84339. Disabled memory contrast is exactly0. This corroborates weak usable binding rather than just a low top-choice score.

## 2. It is not simply too little attention or a broken gradient path

On16 paired representation probes from8 held-out documents, the content slots receive mean29.99% attention at the final employer-query token, averaged across layers/heads. Null gets3.93%. These targeted measurements do not establish the attention distribution for every task, but rule out the proposed simple explanation that the memories are never read in these cases.

Source-only writing, empty physical cache at query time, gradients through a frozen decoder and nonzero QA gradients to writer parameters are covered by local tests; the real GPU gate also checked writer gradients and frozen-backbone equality. Training/evaluation losses and gradients were finite, and both trained backbones passed equality checks. Source input lengths in these representation probes are64–68 tokens; compression is to3 slots per head/layer.

The mean cosine similarity between the first two slot value vectors is0.9831. Swapping all entity-value assignments changes memory values by mean6.73% relative norm. There is some source sensitivity, but the slot outputs are highly similar. This is consistent with global pooling retaining shared content rather than developing distinct binding/addressing roles. Cosine similarity includes shared components and is not proof of an irreversible information loss or a definitive capacity bound. We did not measure all slot-pair cosines.

## 3. The reader/reference also has a binding and calibration limitation

The uncompressed full-source reference gets59/96 answers correct (61.46%) and chooses one of the two actual source values on96/96 questions. It gets both counterfactual versions correct on11/48 pairs. Therefore even the ordinary reader frequently recognizes the relevant values but fails to rank the correct owner's value first.

Its43/48 positive probability-level binding contrasts show that61.5% top-choice accuracy understates its contextual sensitivity. A post-hoc score subtracting disabled-memory candidate NLL raises full-source accuracy to64/96, but learned memory falls to33/96 and still has0 fully correct pairs. This adjustment is a diagnostic, not a new selected benchmark metric, and the disabled wrapper retains a trained null sink whereas the full-source route uses native full attention.

A small GPU ablation (2 documents, paired swaps,3 relations =12 questions per condition) separates lexical/form changes:

|Condition|Learned memory|Full source|
|---|---:|---:|
|Training-like names, source and questions|5/12|8/12|
|Unseen names only|4/12|5/12|
|Held-out question wording only|5/12|10/12|
|Held-out source wording only|5/12|8/12|
|All held out|5/12|6/12|

No single wording change repairs memory performance. This small probe is mechanistic and too small to estimate generalization reliably. The original evaluation changes entity names, source template and question wording simultaneously; its split is therefore stricter than a pure retention test. Entity splits also separate first-syllable families, adding morphological shift.

## 4. More raw memory alone was not an immediate repair

On the same small all-held-out12-question probe:

- Learned3-slot memory:5/12.
- Uncompressed source-token KV in the external-memory path:5/12,1/6 fully correct counterfactual pairs.
- Same raw KV with role logit biases temporarily zeroed:5/12,0/6 pairs.
- Standard full-source reader:6/12.

The diagnostic restores all original biases immediately after scoring and writes no model checkpoints. Raw KV has a larger storage budget and still uses the unpositioned memory route; it is not a matched-capacity ablation or an exact physical-cache oracle. Results do not justify blaming only slot count, or claiming that changing one attention bias solves it. A native positioned-prefix-KV oracle would be needed to isolate the RoPE/reset/read-interface difference cleanly.

## 5. The training curriculum advanced before the basic skill was established

Learned writer validation after128 and256 updates is9/24 correct, exactly matching disabled memory9/24. Nevertheless, fixed step counts advance training into paraphrase and then streaming stages. Stage3 memory performance is7/24 versus disabled9/24. Only the final joint-uptraining transition was competence-gated, and it correctly stayed off.

Thus the regimen made the task harder before demonstrating that short, memory-only binding worked. The writer has8,322,048 parameters but receives only384 source episodes,768 QA targets and2304 canonical fact statements in total. These counts do not prove that more training will solve it; they make a generalization claim from this small run premature. QA CE drops strongly, but that alone is insufficient: teacher-forced fact reconstruction can reward output structure and value vocabulary without proving entity association.

Training also correlates source-template choice with the queried relation in the paraphrase/streaming stages: both use step modulo3. Canonical reconstruction supervises all relations, but the QA curriculum still has an avoidable template/relation shortcut. Counterfactual variants were evaluated in pairs but not optimized as a paired binding-discrimination objective.

## 6. Streaming deterioration measures interference, not erasure

All target slots remain in the growing bank. Distractors concatenate additional slots; there is no eviction or forgetting of these stored semantic slots. The learned system's decline from38/96 to21/96 after127 distractor documents is evidence of read interference/generalization failure, not proof that target facts were erased over time. Document counts are not exact token-distance measurements, and target placement varies in the bank.

## 7. A separate resume implementation bug

The frozen training source matches the audited local source. semantic_training.py lines114–120 incorrectly reference `done` in the training-resume path even though it is assigned only in the evaluation branch, and delete `saved` before reading its step/optimizer fields. Any continuation through that path would fail. I introduced this bug when adapting the evaluation code. The completed384-step jobs started fresh and did not execute that branch, so it does not explain their scores. Exact model checkpoint roundtrip had been verified; exact next-update resumption had not. Repair and a meaningful next-update resume regression test are required before continuing from these checkpoints. The run source was left unchanged during this diagnostic.

## Recommended next actions, in order

1. Establish reader capability on a one-person, one-fact task with exact paired swaps. Compare full text, native positioned KV and the external memory route. Calibrate the reader/bridge before diagnosing compression from it.
2. Make the learned writer pass that short task before adding entities, held-out paraphrases or distractors. Gate each curriculum transition on paired binding success, rather than fixed128-step advancement.
3. Train both counterfactual versions together, with a loss explicitly preferring the correct person's value over the other person's value. Randomize template and relation independently. This directly targets the observed failure.
4. Test entity/relation-addressed writing or slot specialization against the current global pooling at the same slot budget. Consider support-aware attention supervision as an ablation; it is not established here that orthogonality alone will repair binding.
5. After short binding succeeds, evaluate unrelated-memory interference at measured token ages and controlled bank sizes. Keep frozen-reader and later joint-uptraining results separate.
6. Repair resume before any continuation. Do not simply scale the present training run and interpret lower reconstruction loss as factual retention.

These recommendations follow the measured failure; the exact division between writer compression loss and frozen read-interface limitations remains unresolved by this pilot.
