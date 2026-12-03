# Architecture correction: sinks belong to SWA

The user clarified on 9 November that virtual sinks are used with SWA only.
The full-attention competence controls in the clean harness incorrectly inherited
the virtual sinks. The later checkpoint/sink factorial and sink-mechanism studies
reproduced and examined that configuration. Their saved outputs remain valid
measurements of the executed interventions, but those sink-on/full-attention
arms are outside the intended architecture. They do not show that SWA sinks are
harmful, and cannot determine the SWA sink value or positional policy.

## Correct controls and matched architecture

| Purpose | Attention regime | Virtual sinks |
|---|---|---|
| Task/readout competence | Full causal attention from the first token | Off |
| Intended local baseline | Causal SWA from the first token | Original frozen KV on |
| Sink contribution diagnostic | Identical causal SWA and checkpoint | Off |
| Strong direct retrieval | Same SWA backbone plus selected historical blocks | Same original frozen KV on |
| One-hop/PPR comparison | Same SWA backbone plus selected historical blocks | Same original frozen KV on |
| Sparse retrieval ceiling | Same SWA backbone plus explicitly oracle-selected blocks | Same original frozen KV on |

SWA must apply during context prefill as well as question/answer processing.
Encoding the context with full attention and enabling SWA only for the question
would be another mismatched intervention. Preserve the original physical window
(128 tokens in the clean harness), trained sink coordinates, frozen tensor
identity, real-token RoPE, checkpoint and generation/answer rules. Direct,
one-hop and PPR share the same remote-block read budget and gate policy. The
four virtual slots and their storage are counted explicitly; they do not replace
the historical evidence blocks.

SWA on/off measures sink contribution conditional on this checkpoint; both
arms must use the same real window, and the extra virtual-slot cost is reported.
Changing weights or training opportunity would require a separate matched design.
The primary routing comparison retains sinks as requested. Sinks-off SWA is an
ablation, not a replacement selected from an out-of-regime result.

## What is repaired now

The working `hpc/ppr_clean_model.py` full-attention and near-full-attention
controls now bypass virtual sink construction. Its joint-attention reference
supports absent sink logits/values together. The SWA-based sparse paths retain
their original frozen KV and coordinates. Regression checks compare the corrected
full control with ordinary causal SDPA and cached-prefix evaluation, alongside
the existing SWA-plus-remote-plus-sink numerical check.

This is a working-source correction for future releases. No historical source
archive, protocol, score, canonical report or running release is changed. The
archived full-attention mechanism runner intentionally remains a record of its
actual experiment; rerunning that source would repeat its old configuration.

The already completed factorial's `uptrained_off` and `pretrained_off` arms
provide legitimate sink-free full-attention controls on the same inputs and
weights. Reuse their verified outputs instead of spending another run merely
to reproduce them. In the uptrained arm, far generation is colors 8/8, phrases
6/8, code 1/8; near-copy generation is 24/24. Therefore the earlier phrase
failure under full attention with sinks cannot reject the intended SWA model.
The code task/readout limitation persists even in the valid no-sink control.

## Focused next measurement

Before expanding PPR, freeze a separate SWA-only diagnostic on all the same
development backgrounds and task families: SWA with original frozen sinks,
identical SWA with sinks off, and matched SWA plus oracle blocks with the original
sinks. Include both near/far access and all three answer endpoints. Record
sink/evidence mass within the actual sparse attention distribution, not a
full-attention distribution. Preserve per-background clustering and the campaign
budget. No new accuracy threshold, task subset or sink-coordinate sweep is
introduced by this correction. This describes the corrected comparison; no
additional GPU job has been submitted by this amendment.

Once competence and strong direct retrieval are established, compare direct,
one-hop and PPR with sinks fixed on in the shared sparse architecture. The
remaining question is PPR's incremental retrieval value there. The completed
full-attention sink intervention neither establishes nor rules out that value.
