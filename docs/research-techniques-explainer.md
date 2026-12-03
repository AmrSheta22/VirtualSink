# VirtualSink research: techniques, mathematical intuition, literature, and progress

Prepared 8 November 2026. **Evidence cutoff: 6 November 2026.** This document explains the three reviewed research chats and their immediate predecessors. Running-job descriptions are dated snapshots, not a claim about their status on 8 November. It does not amend any registered experimental protocol.

The central research question is whether a language model can preserve useful prediction and retrieval behavior while reading or retaining less context. The experiments attack three different parts of that problem: stabilizing attention with a small KV prefix, carrying information through repeated local attention, and selecting distant blocks to reread.

**Current assessment:** learned full-valued KV prefixes have a small encouraging result that needs confirmation; weak value diffusion has not improved the tested baseline; temporal PPR has not demonstrated an advantage over strong direct retrieval. Wider ordinary attention remains an important, often stronger control.

## 1. The common foundation

### 1.1 What attention actually computes

For one attention head, token representations are projected into queries, keys, and values:

\[
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V.
\]

At position \(t\), attention forms a probability distribution over allowed positions:

\[
a_{tj}=\frac{\exp(q_t^\top k_j/\sqrt d+m_{tj})}
{\sum_i\exp(q_t^\top k_i/\sqrt d+m_{ti})},
\qquad o_t=\sum_j a_{tj}v_j.
\]

The mask is zero for allowed positions and negative infinity otherwise. Keys determine **where to read**; values determine **what is read**. The head outputs are combined and projected back into the residual stream. These are the basic operations introduced in [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

The KV cache stores previously computed keys and values during autoregressive decoding. Caching avoids recomputing the entire prefix, but storage grows with the retained context. Reading fewer entries and storing fewer entries are separate achievements: a sparse reader can still retain the full history.

### 1.2 Sliding-window attention and receptive field

Sliding-window attention, or SWA, permits a token to attend only to a recent window of \(W\) physical positions, including itself. Its attention work scales approximately as \(O(TWd)\) per head instead of \(O(T^2d)\), excluding projections and the feed-forward network. Mistral uses SWA together with grouped-query attention. [Mistral 7B](https://arxiv.org/abs/2310.06825).

Information can travel farther through several layers. With \(L\) strictly local layers, the maximum structural receptive field is approximately

\[
1+L(W-1).
\]

That is a connectivity statement, not a guarantee that a distant name or fact survives. A fact outside one layer's window may still be inside the whole model's receptive field. This distinction matters for interpreting the 512-token diffusion probes.

Grouped-query attention, or GQA, lets several query heads share a key/value head, reducing KV storage. It does **not** imply that those query heads ask the same question. Averaging their query vectors can erase useful differences. [GQA](https://arxiv.org/abs/2305.13245).

### 1.3 Position handling is part of the method

Rotary position embeddings, or RoPE, rotate queries and keys according to position:

\[
\widetilde q_t=R(t)q_t,\quad \widetilde k_j=R(j)k_j,
\quad \widetilde q_t^\top\widetilde k_j=q_t^\top R(j-t)k_j.
\]

The relative rotation changes attention scores. Consequently, retained-prefix attention with absolute positions is a different policy from retained-prefix attention with cache-relative positions. [RoFormer](https://arxiv.org/abs/2104.09864).

The repository also gives virtual slots fixed coordinates and, in some experiments, saturates the query coordinate used to score those slots. An early wider-window control changed both physical width and that saturation rule. Its result remains a valid measurement of the combined policy, but does not isolate the effect of width. The later weak-diffusion experiment fixed virtual coordinates across arms.

## 2. Attention sinks and full-valued KV prefixes

### 2.1 Natural attention sinks and StreamingLLM

Some early tokens receive substantial attention even when their text is not directly relevant to the current prediction. StreamingLLM showed that retaining initial-token KV together with a recent window can stabilize streaming prediction compared with discarding all old tokens. The retained initial tokens provide attention sinks. [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453).

This does not mean that initial tokens store arbitrary facts from the entire stream. Stable language-model loss and accurate recall of an evicted fact are different properties.

The main controls are therefore:

| Policy | What remains available | What it tests |
|---|---|---|
| FIFO | Recent tokens only | Consequences of losing the initial prefix |
| Natural retained prefix | Initial real-token KV plus recent tokens | A strong streaming baseline |
| Frozen virtual KV | Fixed captured vectors plus recent tokens | Whether a shared prefix can replace that role |
| Learned virtual KV | Optimized shared vectors plus recent tokens | Whether prefix adaptation adds value |

The comparison is meaningful only when capacity, position handling, normalization, target tokens, and decoder behavior are matched.

### 2.2 Query-conditioned zero-value sinks

The historical Qwen experiments add a learned sink logit per query head:

\[
s_t=w^\top q_t+b.
\]

The sink participates in the softmax but contributes a zero value. Let \(Z_t=\sum_j e^{\ell_{tj}}\), where \(\ell_{tj}\) are physical-token logits. Then

\[
o_t=\frac{Z_t}{Z_t+e^{s_t}}
\underbrace{\sum_j\frac{e^{\ell_{tj}}}{Z_t}v_j}_{\text{ordinary physical attention}}.
\]

Thus, at fixed queries, keys, and values, a zero-value sink is a **query-dependent attenuation of the physical attention output**. It provides a way to allocate probability mass without reading additional content. A bias-only sink removes the query dependence; a fixed-logit sink removes learning as well.

This algebra explains why a zero-value sink and a full-valued prefix must not be pooled as one architecture. The former changes normalization; the latter can also contribute a nonzero vector.

Historical uptraining updated attention projections and sink parameters while leaving other components fixed. An anti-collapse auxiliary objective was used in some runs. Therefore, a sink-plus-regularizer versus standard-attention comparison does not isolate the sink alone. The interrupted no-auxiliary run is not a completed matched control.

The Qwen 0.5B work found benefits against naive FIFO under its evaluated conditions, but did not establish superiority over a faithful rebased retained-prefix baseline. The later larger-model zero-value replication was negative according to the corrected investigation registry. These findings should not be relabeled as results for learned Pythia KV prefixes. Sources: [historical Qwen report](/E:/repos/VirtualSink/docs/reports/Qwen_VirtualSink_Uptraining_Initial_Findings.md) and [corrected registry](/E:/repos/VirtualSink/docs/kv-research-investigation-20261106.md).

### 2.3 Frozen and learned full-valued prefixes

Add \(m\) virtual keys \(K_*\) and values \(V_*\). The output becomes

\[
o_t=\operatorname{softmax}\left([
q_tK^\top/\sqrt d,\ q_tK_*^\top/\sqrt d]
\right)\begin{bmatrix}V\\V_*\end{bmatrix},
\]

with the experiment's masks and positional transformations understood. The physical tokens and virtual slots share **one normalization denominator**.

The connection to prefix-tuning is direct: both expose trainable continuous prefix representations to a language model while potentially freezing the backbone. However, the original prefix-tuning work addressed task adaptation, whereas these experiments test streaming prediction under a fixed cache budget. That literature motivates the parameterization; it does not establish our streaming benefit. [Prefix-Tuning](https://aclanthology.org/2021.acl-long.353/).

The factorial separates three interventions:

- **Keys only:** change when and how strongly virtual slots are addressed.
- **Values only:** change the content they supply while keeping their keys fixed.
- **Joint KV:** change both addressing and content.

These are mechanistic descriptions at fixed upstream features. Across a multilayer model, changing values also changes later hidden states and queries, so the full effects are coupled.

A static shared prefix is not a stream-specific memory writer. It can learn broadly useful calibration or feature corrections, but cannot update itself with a newly observed person's address. Conversely, a frozen virtual prefix and a retained physical prefix can be equivalent if their actual tensors, visibility, positions, scaling, and normalization are identical.

### 2.4 Initialization, recurrent memory, and semantic writing

Captured initialization uses actual projected KV from training tokens. Capturing sequentially and capturing in a parallel forward are different procedures unless their attention policies agree. Prefix capture must be documented, and test outcomes must not select the initializer.

An alternative historical experiment updated the virtual keys to the cumulative mean of evicted raw keys:

\[
\mu_{n+r}=\frac{n\mu_n+\sum_{i=1}^{r}k_i}{n+r}.
\]

It used fixed nonzero values. The update is causal and constant-size, but an average need not preserve useful addresses or entity bindings. On the one inspected PG19 book, its post-region PPL was about 65.19–65.24, versus 11.61 for natural StreamingLLM: a negative result for that policy, not a general impossibility result for recurrent memory. [Mean-evicted-key study](/E:/repos/VirtualSink/docs/pythia-mean-evicted-kv-20261030.md).

Recurrent and learned-writer ideas are related but distinct. Transformer-XL carries representations between segments; RMT uses memory tokens; ICAE compresses context into learned slots; MAC stores document-derived representations and uses a question-conditioned read mechanism. These establish precedents for **content-dependent memory**, not evidence that a static sink remembers facts. [Transformer-XL](https://arxiv.org/abs/1901.02860), [RMT](https://arxiv.org/abs/2207.06881), [ICAE](https://arxiv.org/abs/2307.06945), [MAC](https://arxiv.org/abs/2403.04317).

A generic learned writer is \(M=f_\theta(\text{source})\), followed by answer loss \(-\log p_\phi(y\mid q,M)\). A frozen decoder \(\phi\) can still transmit gradients to \(M\). Detaching \(M\), or using `no_grad` over the entire read computation, can eliminate the very supervision intended to teach the writer.

The repository's semantic-memory diagnosis found a binding problem: the system often recovered a city present in the source but failed to associate it with the queried person. In the inspected city cases, it chose a source city in 32/32 questions and the correct person's city in only 16/32. This suggests weak usable binding; it does not uniquely identify whether writing or reading lost the information. [Semantic-memory diagnosis](/E:/repos/VirtualSink/docs/semantic-memory-diagnosis-20261031.md).

### 2.5 Progress and the next decisive comparison

Completed Pythia-410M factorial, three paired order seeds and twelve PG19 books, on the registered post-region targets:

| Policy | Reported aggregate PPL |
|---|---:|
| Natural StreamingLLM | 15.393167 |
| Frozen virtual KV | 15.448804 |
| Values-only training | 15.363084 |
| Joint KV training | 15.354304 |

Joint KV improved PPL by approximately **0.2525%** against natural StreamingLLM; values-only improved it by approximately **0.1954%**. The additional joint-versus-values benefit was small and its exploratory uncertainty interval crossed zero. Two historical numerical diagnostic failures remain recorded failures; the registry does not declare every original gate passed. [Investigation registry](/E:/repos/VirtualSink/docs/kv-research-investigation-20261106.md).

The scaled study increases unique training data and tests three value learning rates across values-only and joint training, with three seeds: eighteen candidates. Four development books select rates; twenty fresh-to-campaign test books provide confirmation. At the reviewed 6 November update, eight candidates had completed, four were running, six were queued, and confirmation had not begun. That is **not** a current 8 November job-status report.

Three reproduced engineering defects were repaired in separate releases: an unassigned variable on completed-step resume, NaN errors potentially passing a maximum-based check, and duplicate log steps after rollback. Pinned-environment regression checks passed; a separate finite-aware GPU checkpoint audit was queued. Tests establish specific correctness properties, not a quality gain.

The proposed follow-up compares identical targets under small and large caches:

\[
D=(L_{\mathrm{trained,small}}-L_{\mathrm{trained,large}})
 -(L_{\mathrm{frozen,small}}-L_{\mathrm{frozen,large}}).
\]

A negative \(D\) means training reduces the loss penalty associated with this cache intervention. It does not uniquely prove an eviction mechanism, because available context, positions, and hidden-state trajectories can also change. This is a designed follow-up, not a completed experiment. [Cache-intervention plan](/E:/repos/VirtualSink/docs/kv-cache-intervention-plan-v1-20261106.md).

## 3. Intra-layer value diffusion and query-aware rereading

### 3.1 The literature connection: predict, then propagate

APPNP separates prediction from repeated graph propagation, using restart toward initial predictions to control mixing. Its demonstrated setting is graph learning, not causal language-model attention. Our application substitutes a token-attention operator and must be evaluated on its own merits. [Predict then Propagate](https://arxiv.org/abs/1810.05997).

The following equations explain the repository's operators. They are mathematical analysis of this adaptation, not a claim that APPNP established its language-model behavior.

Let \(P\) be the row-normalized causal physical-token attention matrix. Compute Q, K, and V once, then reuse \(P\) across propagation steps. A restart recurrence is

\[
H^{(0)}=V,\qquad H^{(k+1)}=(1-\alpha)PH^{(k)}+\alpha V.
\]

With \(\beta=1-\alpha\), expansion gives

\[
H^{(K)}=\beta^K P^K V+
\alpha\sum_{i=0}^{K-1}\beta^iP^iV.
\]

This mixes different path lengths. It does **not** eliminate long-path attenuation: the longest component still contains \(\beta^K\), and each path also multiplies its attention probabilities. Restart preserves a short-path contribution rather than guaranteeing strong long-distance transport.

### 3.2 Why the anchored variant matters

Restarting to raw \(V\) changes the one-hop operator: it injects an un-attended value term. The repository's anchored version instead uses

\[
Z_1=PV,\qquad Z_{k+1}=(1-\alpha)PZ_k+\alpha Z_1.
\]

It preserves ordinary physical attention at one hop. At two hops,

\[
Z_2=\alpha PV+(1-\alpha)P^2V.
\]

With \(\alpha=0.9\), that is 90% ordinary attention and 10% two-hop transport. A separate uniform variant averages \(PV,P^2V,\ldots,P^KV\). Warm-starting gradually increases the contribution of the modified operator during training; layer-selective diffusion applies it only in selected layers.

For physical window \(W\), \(K\) hops have maximum support \(1+K(W-1)\). Thus \(W=124\) gives support 247 at two hops and 493 at four hops. This does not make the operator equivalent to two or four Transformer layers: it repeats no new Q/K/V projection, feed-forward computation, or learned nonlinear transformation.

### 3.3 Frozen sinks must be accounted for explicitly

Let \(G_t\) be the physical probability mass under joint physical-plus-prefix attention, and let \(S_t\) be the weighted frozen-value contribution. Ordinary attention can be decomposed as

\[
o_t=G_t(PV)_t+S_t.
\]

The anchored diffusion version computes \(o_t=G_t(Z_K)_t+S_t\): the frozen source is added once. The original alternative reinjected a frozen-source contribution during each recurrence. These are distinct architectures, even if both are called diffusion. Repeated source injection changes the mixture and cannot be silently substituted.

### 3.4 Why more connectivity may make prediction worse

For two hops,

\[
(P^2)_{tj}=\sum_iP_{ti}P_{ij}.
\]

The intermediate token \(i\) reads according to **its own** query, not the final query at \(t\). A bridge token may therefore pass information that was useful to it but irrelevant to the final question. A structural path to a fact is weaker than query-relevant access to that fact.

Repeated averaging can also make token representations less distinguishable. Graph-learning literature calls related behavior oversmoothing, but a directed, input-dependent causal attention matrix is not automatically covered by every graph oversmoothing result. Lower observed variance is a diagnostic, not proof of the cause of a language-model loss increase. [Deeper Insights into Graph Convolutional Networks](https://arxiv.org/abs/1801.07606).

Finally, no new parameters does not mean no new cost. Each propagation incurs attention-value work and may retain intermediates for backpropagation. Efficient banded implementations avoid a dense \(T\times T\) matrix, but actual memory and latency still require measurement.

### 3.5 From diffusion to rereading original KV

Query-aware rereading uses local paths to discover older candidate positions, then scores their **original keys with the current query**. Conceptually:

\[
\text{local bridges}\rightarrow\text{older candidates}
\rightarrow q_t^\top k_j\rightarrow\text{read original }v_j.
\]

This separates candidate discovery from final content selection. The early version reserved a fixed mixture weight for the remote branch. The joint-normalization version places local tokens, selected remote tokens, and frozen slots in one softmax, letting their logits determine the mixture.

The shared-block variant selects a contiguous older block using approximate two-hop mass:

\[
\mathrm{score}(B)=\frac1H\sum_h\sum_{i\in\mathcal I_{t,h}}
P^{(h)}_{ti}\sum_{j\in B}P^{(h)}_{ij}.
\]

Here \(\mathcal I_{t,h}\) contains selected local bridges. All heads share the selected block, but each head performs its own query-key read. This is a repository-specific heuristic, not a reproduced result from APPNP, Quest, or InfLLM.

### 3.6 Progress

The initial 32-update diffusion pilot was strongly negative: frozen one-hop PPL was about 19.42, anchored two-hop 37.96, anchored four-hop 83.05, and the original four-hop recurrence 95.91. Warm-starting reduced the initial disruption but did not produce a final gain at the tested budget. [Initial pilot](/E:/repos/VirtualSink/docs/swa-value-diffusion-20261104.md), [warm-start study](/E:/repos/VirtualSink/docs/swa-diffusion-warmstart-20261104.md).

The stronger controlled follow-up used 512 updates, three seeds, fixed prefix coordinates, and 10% two-hop mixing:

| Method | Final PPL | Choice accuracy at distances 160/240 |
|---|---:|---:|
| Ordinary frozen SWA | 14.745 | 12.5% |
| Wider frozen SWA | 14.028 | 100% |
| Weak diffusion, all layers | 14.760 | 12.5% |
| Weak diffusion, every fourth layer | 14.747 | 12.5% |

Weak mixing largely removed the severe quality penalty, but did not improve measured loss or recall. Eight-choice chance is 12.5%. These are reset-block synthetic probes and same-corpus language-model tests, not general streaming retrieval results. [Verified weak-diffusion study](/E:/repos/VirtualSink/docs/swa-weak-diffusion-20261105.md).

The latest shared-block rereading diagnostic completed 1,632 forwards with no training. Pooled remote-choice accuracy was **15.625%**, versus **12.5%** for the adjacent SWA-156 budget control, **100%** for wider SWA, and **84.375%** for the source-position oracle. Source-color candidate coverage was only **25%**. It missed the predeclared coverage and improvement gates, so conditional training was not launched.

Matched attention dot-product work did not produce matched runtime: measured core medians were 80.680 ms for shared-block routing, 35.158 ms for the split adjacent control, and 12.443 ms for native SWA-156. These K80 measurements exclude QKV/output projections and the feed-forward network; total selection work and storage were not matched. They establish no serving advantage. [Verified shared-block results](/E:/repos/VirtualSink/artifacts/swa-block-rerank-diagnostic-20261106-r1/FINAL-RESULTS.md).

## 4. Direct block retrieval and temporal Personalized PageRank

### 4.1 Routing is different from value diffusion

Value diffusion mixes value vectors along token-attention paths. Temporal PPR instead assigns scores to historical **blocks**, selects a small number, and performs attention over their original tokens.

The main configuration uses 128 local positions, two remote blocks of 32 tokens, and four frozen prefix slots. Selection is a resource-allocation decision: which 64 distant tokens should be exposed to the reader?

### 4.2 Mean landmarks, token-max, refreshed queries, and heads

A cheap block landmark is its mean raw key:

\[
\bar k_B=|B|^{-1}\sum_{j\in B}k_j,
\qquad s_B=q^\top\bar k_B.
\]

An important token can disappear into the mean. Token-max instead uses

\[
s_B=\max_{j\in B}\operatorname{sim}(q,k_j).
\]

This preserves a strong individual match but scans more vectors and can overreact to an irrelevant extreme. Raw dot product incorporates vector norms; cosine similarity removes them. Changing both pooling and normalization prevents attributing a result to pooling alone.

A block's first query may also be stale by the time its final question token arrives. Refreshed routing scores with the current query. Headwise maximum scoring preserves a strong match from one query head; averaging queries can cancel it. For example, queries \((1,0)\) and \((-1,0)\) average to zero even though each has a clear preference.

### 4.3 Compact indexes: Quest and representative tokens

Quest stores coordinatewise key minima and maxima for each page. For raw dot products,

\[
q^\top k_j\leq\sum_r\max(q_r k^{\min}_{B,r},q_r k^{\max}_{B,r})
\quad(j\in B).
\]

The bound cheaply identifies promising pages before exact attention. It is not directly a bound for independently normalized cosine keys. The local `quest_refresh` arm borrows this indexing idea, not Quest's complete optimized system or its published speedups. [Quest](https://arxiv.org/abs/2406.10774).

InfLLM provides a related precedent for retrieving context blocks through representative tokens and an external memory mechanism. The local representative-key arm is an adaptation, not an exact reproduction. [InfLLM](https://arxiv.org/abs/2402.04617).

H2O and SnapKV are useful neighboring baselines: they select or retain KV using attention-derived importance, rather than assuming every past position is equally useful. Neither establishes that graph propagation improves our block ranking. [H2O](https://arxiv.org/abs/2306.14048), [SnapKV](https://arxiv.org/abs/2404.14469).

### 4.4 PPR mathematics and temporal causality

Let \(P\) be a row-stochastic transition matrix between blocks, \(r\) a query-specific restart distribution, and \(\pi\) a column vector of block scores:

\[
\pi^{(k+1)}=\alpha r+(1-\alpha)P^\top\pi^{(k)}.
\]

For \(0<\alpha\leq1\), its stationary solution is

\[
\pi^*=\alpha[I-(1-\alpha)P^\top]^{-1}r
=\alpha\sum_{i=0}^{\infty}(1-\alpha)^i(P^\top)^ir.
\]

The series explains the idea: start near query-relevant blocks, then spread some score to related blocks while repeatedly returning to the query's preference. Finite \(K\) is a truncated iterative computation, not proof of convergence. This shares restart-propagation mathematics with APPNP; here the output is a routing score rather than a propagated prediction. [APPNP](https://arxiv.org/abs/1810.05997).

The initial temporal graph used backward local edges and power-of-two shortcuts, optionally reweighted by semantic similarity. Structural reachability is not semantic relevance. Backward-only links can also favor one fact order: a newer relation can point to an older value, while the reverse arrangement may be harder to traverse.

Query-time causality means that every node, feature, and edge used for routing must be available by the current query. Edges in both directions between already observed blocks can be causal. Building a graph using future features and masking only its final output cannot undo the leakage.

The repaired design compares direct selection, one graph expansion, and finite-step PPR on the same available graph. It also tests both fact orders. This is necessary to isolate the value of propagation from differences in candidate availability.

### 4.5 Pair selection and anchored complements

Two independent top-ranked blocks may retrieve the same part of a two-fact answer. A pair reranker therefore combines query relevance with a link between candidate blocks, schematically:

\[
s(a,b)=z(r_a)+z(r_b)+\lambda z(\mathrm{link}(a,b)),
\]

where \(z\) standardizes scores over the eligible comparison set. The anchored variant preserves the strongest direct candidate and searches for a complementary second block. This reduces the risk that a noisy pair score discards the one useful direct match.

The completed anchored study did not establish an advantage: direct raw/cosine selection each scored 20/96 choice answers, while anchored raw/cosine scored 18/96 and 21/96. Paired intervals included zero. These are exploratory selector results, not evidence that PPR works. [Diagnosis and evidence ledger](/E:/repos/VirtualSink/docs/ppr-clean-diagnosis-20261106.md).

### 4.6 Attention gates and the gradient problem

A selected block can receive a router bias:

\[
\ell_{tj}^{\mathrm{effective}}=q_t^\top k_j/\sqrt d+\log g_{B(j)}.
\]

This changes both the route's influence on attention and the gradient path to continuous selector scores. SAS uses continuous scores inside attention during training to optimize ranking; its inference procedure removes those training gates. The original local gated variants retained their gates at evaluation, so they were not identical to that procedure. [SAS](https://arxiv.org/html/2609.13141v1).

Ordinary hard top-k indices are discrete. If selector scores affect the output only through those indices, standard backpropagation has no direct relevance gradient through the choice. Shared Q/K features may still change because they participate elsewhere in attention, but that is not equivalent to training the ranking decision end to end.

Gating is also a confound: comparing a gated direct selector with ungated PPR mixes selection and attention weighting. The matched ungated comparison removed the original positive attribution to PPR. Additional-test CE was 2.810329 for the wider SWA control, 2.820599 for direct semantic retrieval, and 2.832623 for PPR. Lower is better. [Corrected diagnosis](/E:/repos/VirtualSink/docs/ppr-clean-diagnosis-20261106.md).

### 4.7 Progress and the readout repair

Historical token-max cosine selection showed a modest signal—19/96 choice answers versus 12/96 for semantic/PPR controls—but not broad retrieval competence. A full-block oracle reached 75/96 candidate-choice answers while only 31/96 next-token predictions were correct. Those endpoints must not be described as unrestricted multi-token generation.

The old benchmark also placed evidence differently in distractor and neutral conditions. New random seeds did not fix that shared generator confound. The repaired benchmark holds evidence geometry fixed within distractor pairs and varies distance, fact order, and query phase independently.

The first repaired competence screen completed all 72 cases and failed its registered generated-answer gate. Formatting explained some failures: correct colors followed by a period were rejected. Code cases also returned intermediate aliases, which punctuation normalization could not repair. The downstream comparisons stopped.

A separately registered readout amendment introduced fresh development backgrounds, worked examples, explicit code-lookup instructions, bounded blank-line handling, and whole-answer normalization. It retains strict scoring alongside the normalized score and does not rewrite the old failure. Its new gate requires both near-copy full-attention competence and far-access competence through full attention or the whole-question oracle, in every task family.

The amendment also expanded cached-versus-parallel checks to all ten policies across a block boundary. Thirty-two cluster tests passed. At the latest reviewed update, the new 96-case qualification was running; no result from it or from sealed confirmation was available. [Readout amendment](/E:/repos/VirtualSink/docs/ppr-readout-repair-20261106.md).

One comparison remains bundled: `mean_stale` uses raw-dot mean keys, while `max_stale` uses cosine token-max; Quest also uses raw scores against a cosine exact comparator. A future matched-normalization control is needed for a specific pooling or index-quality claim. Existing frozen runs should retain their registered definitions and be interpreted as policy comparisons.

## 5. How to interpret the research evidence

### 5.1 Loss, perplexity, and actual answers

For target losses \(\ell_i=-\log p(x_i\mid x_{<i})\),

\[
\mathrm{CE}=N^{-1}\sum_i\ell_i,\qquad
\mathrm{PPL}=\exp(\mathrm{CE}).
\]

A CE difference \(\Delta\) corresponds to PPL ratio \(e^\Delta\). Aggregate CE according to the declared token/document weighting and exponentiate afterward; averaging perplexities generally gives a different statistic.

Candidate-choice accuracy asks which supplied answer has the best likelihood. Generated-answer accuracy asks whether the model produces an acceptable answer without being restricted to those candidates. Full-sequence likelihood, per-token likelihood, first-token ranking, strict generated match, and normalized generated match are different endpoints.

The new multi-token tasks score complete canonical answer sequences, including the registered terminator, and separately run unrestricted greedy generation. Canonical answer NLL is not the total probability of every surface form accepted by normalization.

### 5.2 What the controls reveal

| Control | Diagnostic purpose | Limitation |
|---|---|---|
| Near-copy evidence | Can the reader solve the local task? | Does not establish distant access |
| Full attention | Can this checkpoint use the full context? | May itself fail or be distracted |
| Source-position oracle | What happens with privileged access to evidence? | Does not supply the answer or guarantee successful use |
| Candidate-restricted oracle | Is the evidence already in the shortlist? | Cannot repair missing candidates |
| Counterfactual source swap | Does the answer respond to the source binding? | Paired variants share a background |
| Missing-source input | How much is explained by priors or guessing? | Must not be counted repeatedly as independent data |
| Wider ordinary SWA | Does straightforward extra access solve the problem? | May cost more; match the relevant budget explicitly |

RULER motivates testing retrieval, tracing, and other context-dependent skills rather than relying on a single needle task. The repository's synthetic tasks are its own benchmarks, not official RULER results. [RULER](https://arxiv.org/abs/2404.06654).

### 5.3 Independence, selection, and practical usefulness

Many labels or factor combinations on one background do not create many independent backgrounds. Compare methods on paired examples, aggregate appropriately, and resample whole backgrounds or documents. When several training seeds exist, crossed seed/document resampling can describe both sources of variation, although three seeds provide weak information about seed variability.

Development data may guide method or learning-rate selection. Confirmation data should remain untouched until that selection is fixed. Repeatedly improving prompts on development is legitimate if disclosed; relabeling old failures or treating the reused development set as independent confirmation is not.

Statistical evidence and practical benefit are separate. The KV follow-up's prospective 0.5% all-region PPL and 2% cost thresholds are decision rules, not universal scientific constants. Likewise, PPR's prospective five-percentage-point generated-answer improvement is a registered minimum useful effect, not a guarantee of adequate power.

### 5.4 Correctness and efficiency require separate evidence

Useful numerical checks compare dense versus sparse operators, parallel versus cached decoding, gradients, causal availability, and behavior through cache or block boundaries. Resume checks should compare the next update after restoration, including optimizer, scheduler, RNG, and data-order state. Finite checks must run before reductions that could hide NaN values.

Implementation tests do not establish a scientific improvement. Conversely, a negative scientific result is not necessarily a broken implementation.

Efficiency reporting should distinguish attention dot products, selection/index work, projections and feed-forward work, resident KV, index storage, transient buffers, CPU/GPU transfers, prefill latency, and decode latency. A method that retains all historical Q/K/V has not demonstrated bounded-memory streaming merely because each query attends sparsely.

## 6. What the combined results currently suggest

| Research direction | Supported conclusion at the evidence cutoff | What would materially strengthen it |
|---|---|---|
| Learned full-valued KV | Small Pythia gain over natural retained-prefix attention | Complete frozen confirmation, independent checkpoint audit, matched cost measurements, then cross-domain/model replication |
| Zero-value query sinks | Can change normalization and help against some FIFO baselines | Matched bias-only/no-auxiliary controls and strong positional/cache baselines |
| Static/recurrent pooled memory | Some policies are ineffective; usable binding remains difficult | Separate writer, positioning, and reader competence with counterfactual tasks |
| Value diffusion | Strong mixing harmed quality; weak mixing gave no measured gain | A new mechanism justified by diagnostics, rather than a larger unstructured sweep |
| Query-aware rereading | Privileged source access helps, but tested selection is inadequate | Better candidate selection under matched normalization and measured system cost |
| Temporal PPR | No demonstrated advantage over direct retrieval | Competent tasks, matched graph/features/gates, a strong direct baseline, and sealed confirmation |

The most productive interpretation is that these methods address different bottlenecks. Prefixes can improve attention calibration without storing new facts. Diffusion can expand connectivity without preserving the information needed by the final query. Retrieval can expose evidence without ensuring that the reader uses it. Sound experiments identify which of these stages is failing before adding complexity.

## 7. Reading guide and provenance

For the original literature, follow the primary-paper links beside each mechanism. The descriptions distinguish published ideas from repository-specific adaptations; no published speedup or quality result is treated as a result for this implementation.

For the experiment record, start with the [research audit](/E:/repos/VirtualSink/docs/research-audit-20261106.md), then the [KV registry](/E:/repos/VirtualSink/docs/kv-research-investigation-20261106.md), [weak-diffusion results](/E:/repos/VirtualSink/docs/swa-weak-diffusion-20261105.md), [shared-block results](/E:/repos/VirtualSink/artifacts/swa-block-rerank-diagnostic-20261106-r1/FINAL-RESULTS.md), [PPR diagnosis](/E:/repos/VirtualSink/docs/ppr-clean-diagnosis-20261106.md), and [PPR readout amendment](/E:/repos/VirtualSink/docs/ppr-readout-repair-20261106.md).

This explainer is a synthesis of inspected code, protocols, saved reports, and the three referenced chats. It is not a new independent replay of every historical GPU run. Subsequent results should be appended with their own date and provenance rather than silently replacing the status snapshot above.
