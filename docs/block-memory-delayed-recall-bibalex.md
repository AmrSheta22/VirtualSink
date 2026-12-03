# Block-memory delayed recall

Authorized 30 October 2026 to directly test retention across the 128-token sliding window.

Uses completed Qwen2.5-0.5B long-uptraining validation-selected checkpoints, step 2048; no training or checkpoint selection on recall scores. Isolated remote/local artifact name: block-memory-retrieval-qwen05-20261030-r1.

Six policies: block enabled; its content reads disabled; its content values zeroed; all its virtual reads disabled; separately trained null; separately trained FIFO. Policies use the same dataset hash and balanced counterfactual prompts.

For each of eight item keys/backgrounds, test all eight single-token color assignments. Only the answer token in the original fact changes. Four backgrounds contain neutral prose and four also contain unrelated item/color records. Filler gaps: 0, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384 tokens. Actual answer-to-query prediction distances include the fact suffix and question, and are recorded separately. Each gap has 64 paired cases; chance forced-choice accuracy is 12.5%.

Primary metric: eight-way forced-choice accuracy by gap and filler type. Also report unrestricted next-token answer accuracy, candidate NLL, full-vocabulary answer NLL. Controls: missing answer at every gap; repeated correct fact immediately before the final query at 16K. Poor nearby-fact performance limits interpretation of recall failure. Query branches preserve pre-query state, verified by a dedicated test. Treat eight key/background blocks as the independent units; labels within each block are counterfactual pairs, not independent seeds. This is one trained seed and a synthetic format.

Each inference batch contains one key and all eight assignments. State persists through filler and grows per the trained architecture; resets only between cases. No query tokens leak into the carried filler trajectory. Each policy emits 1472 rows and an explicit completion marker with dataset hash and peak allocated GPU memory. Preparation runs dataset/branch tests in Slurm before six dependent GPU jobs. Frozen source hashes and plan are in artifacts; jobs.tsv is authoritative.

Jobs: preparation 218799; block 218800; no_memory 218801; zero_values 218802; virtual_disabled 218803; null 218804; FIFO 218805. Each GPU allocation has a 24-hour limit. The existing article evaluation and its checkpoints are unchanged.
