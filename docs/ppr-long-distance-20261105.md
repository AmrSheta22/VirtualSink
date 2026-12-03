# Long-distance T-PPR routing mechanism screen

This is the requested direct test beyond the local router K*W bound. All seven
routing policies use the same frozen wider-SWA-trained Qwen2.5-0.5B checkpoint
(pilot seed1729), exact four frozen KV slots, FP32 attention kernel and source
runtime. No new training or model-specific router adaptation. Three seeds here
generate different keys/backgrounds; they are not independent trained models.

Policies: 192-token SWA; 128 local plus two seeded random remote blocks; direct
semantic top-2; local-only PPR K8; local+dyadic PPR K1; local+dyadic PPR K8; and
an oracle. Remote budgets are per shared KV head group. Alpha=.15, semantic
mixture=.5, block size32. Every gate bias is disabled. The oracle supplies the
known fact block(s) only to the final query block at each layer; elsewhere it
uses local128. Its unused single-fact slot receives a deterministic non-evidence
remote block. Oracle locations never depend on the counterfactual truth value.

Nominal context/distance pairs: (4096,256), (4096,2048), (8192,2048), (8192,6144).
There are single-record and two-record color questions. Each key/background is
paired with all eight single-token colors, changing exactly one distant source
token. A two-record question links an item to another item's color; both evidence
records fit in distinct individual 32-token blocks, outside the local window.
Filler alternates neutral prose and unrelated-item color records. Actual label
distances are recorded; block offsets include both dyadic and non-dyadic ages.

The primary answer-predicting query token starts a fresh block, after the full
question is available: input lengths4097/8193. The hardest 8K/6K groups also have
a separately reported alignment stress case at offset16 (length8209), where the
block's first router query precedes the question. This exposes rather than hides
the first-token-per-block routing limitation.

Three dataset seeds x four context/distance pairs x two tasks =24 primary groups,
192 primary examples per router. Six alignment stress groups add48 examples.
Seven routers require1680 model forwards. The eight labels within each group are
counterfactuals, not independent samples; stress groups share primary backgrounds.

Preparation pins the original tokenizer SHA256, builds and hashes every tokenized
template before scoring, reproduces the saved common checkpoint's scores and
checks routing interception against the original semantic implementation.
Qualification adds56 forwards:16 near-copy cases,16 far-oracle cases and24
identical-missing-answer prompts. The missing prompt is evaluated against all
eight balanced truths mathematically, not counted as eight independent forwards.

Task competence at the hardest aligned condition requires near-copy forced-choice
accuracy >=.75 and oracle accuracy >=.50, assessed per task on data seed1729.
Failure is a scientific outcome: every policy and row is still retained, but
answer-accuracy comparisons for unqualified tasks are not interpreted as router
quality. Oracle evidence recall must be exactly one. The 192-local SWA candidate
logits must be identical across distant counterfactual labels beyond its entire
24-layer receptive field of4584 tokens (the6K cases).

Primary outputs: per-condition, per-KV-group evidence recall@2 at the final layer;
mean-layer recall; answer exact choice/greedy accuracy and NLL, subject to task
competence. Any-layer/head union recall is labeled separately because its union
is larger than a single top-2 budget. Route records contain only selected indices
for the scored block; source causality and structural bounds are checked. K8
local-only reach is at most1024 tokens per router, not the whole network's
receptive field. Underlying model layers can compose multiple retrieval steps.

All original model/checkpoint/source/prefix hashes and every dataset/source hash
are verified. Live model parameter hashes must stay identical across controls
and policies. No original experiments or environments are changed. Each policy
runs in a fresh process. Report incomplete/failed cases explicitly; never relax
gates or suppress unqualified tasks. Historical token KV stays resident, and
instrumented timing includes route-record synchronization; no production speed
or bounded-memory claim follows.

Run: `hpc/deploy_ppr_distance.py --submit`. Local artifacts:
`artifacts/ppr-long-distance-20261105-r1`. MOHESR main/A100 MIG, one active worker
under the observed account quota, with preparation/qualification and dependent
seven-policy array followed by a verification report.
