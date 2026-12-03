"""Metadata-free scoring and prefix-specific graph diagnostics, FP32 reference.

Quest-style box bounds and InfLLM-inspired representative keys are scoped
adaptations, not reproductions of their complete serving implementations.
"""
import math
import torch
import torch.nn.functional as F


def stable_topk(scores, k):
    if not torch.isfinite(scores).all(): raise ValueError('finite scores required')
    return torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :k]


def index_keys(keys, block_size=32, kind='mean', representatives=4, queries=None):
    """keys G,N,D: only COMPLETE blocks are accepted, already in query past.

    Representatives use mean *following* queries within the completed block.
    All features are available at block end; no later/global queries are used.
    """
    if keys.ndim!=3 or keys.shape[-2]%block_size: raise ValueError('complete G,N,D blocks required')
    g,n,d=keys.shape; tiles=keys.float().reshape(g,n//block_size,block_size,d)
    if kind=='mean': return tiles.mean(-2).unsqueeze(-2)
    if kind=='exact': return tiles
    if kind=='quest': return torch.stack((tiles.amin(-2),tiles.amax(-2)),-2)
    if kind!='representative' or queries is None or queries.shape!=keys.shape:
        raise ValueError('representative index requires G,N,D historical queries')
    if not 1<=representatives<=block_size: raise ValueError('invalid representative count')
    qt=queries.float().reshape_as(tiles)
    # Significance to subsequent queries in the SAME completed block. Equal
    # zero score for last token; deterministic lower-offset ties.
    following=qt.flip(-2).cumsum(-2).flip(-2)-qt
    count=torch.arange(block_size-1,-1,-1,device=keys.device).clamp_min(1)
    significance=(tiles*following/count[:,None]).sum(-1)
    pos=stable_topk(significance,representatives)
    return tiles.gather(-2,pos[...,None].expand(-1,-1,-1,d))


def content_scores(query, index, *, cosine=True, aggregation='mean_query', kind='exact'):
    """query G,H,Q,D -> G,Q,M. All GQA heads share only TWO selected blocks.

    mean_query matches the old head-averaged feature; mean_score/max_score
    aggregate independent head relevance while keeping the read budget fixed.
    """
    if query.ndim!=4 or index.ndim!=4 or query.shape[0]!=index.shape[0] or query.shape[-1]!=index.shape[-1]:
        raise ValueError('G,H,Q,D queries and G,M,R,D index required')
    if aggregation not in ('mean_query','mean_score','max_score'): raise ValueError('unknown aggregation')
    q=query.float().mean(1,keepdim=True) if aggregation=='mean_query' else query.float()
    keys=index.float()
    if cosine:
        if kind=='quest': raise ValueError('Quest bound here supports raw scores only')
        q=F.normalize(q,dim=-1);keys=F.normalize(keys,dim=-1)
    if kind=='quest':
        # sum_d max(q_d*kmin_d, q_d*kmax_d), a valid raw dot bound.
        lo,hi=keys.unbind(-2)
        scores=torch.maximum(q[...,None,:]*lo[:,None,None],q[...,None,:]*hi[:,None,None]).sum(-1)
    else:
        scores=torch.einsum('ghqd,gmrd->ghqmr',q,keys).amax(-1)
    if not cosine: scores=scores/math.sqrt(q.shape[-1])
    return scores.amax(1) if aggregation=='max_score' else scores.mean(1)


def prefix_graph(features, available_at, query_time, *, degree=8, backward=False):
    """Build FROM the available prefix, never global-topk-then-mask.

    Rows/columns are historical nodes; both directions are allowed in prefix
    mode, but no edge or endpoint can be available after query_time. Source
    features must have been finalized at available_at, not recomputed using
    future attention. Returns original IDs and row-stochastic P.
    """
    if features.ndim!=2 or len(available_at)!=len(features): raise ValueError('bad graph features')
    ids=torch.nonzero(available_at<=query_time).flatten()
    x=F.normalize(features[ids].float(),dim=-1);m=len(ids)
    if not m: raise ValueError('empty available prefix')
    scores=x@x.T
    allowed=~torch.eye(m,dtype=torch.bool,device=x.device)
    if backward: allowed &= ids[:,None]>ids[None,:]
    scores=scores.masked_fill(~allowed,-torch.inf)
    edges=torch.argsort(scores,dim=-1,descending=True,stable=True)[:,:min(degree,m)]
    p=torch.zeros_like(scores)
    for i in range(m):
        js=edges[i][allowed[i,edges[i]]]
        if not len(js): p[i,i]=1.
        else: p[i,js]=scores[i,js].softmax(0)
    return ids,p


def graph_routes(content, transition, *, method='direct', steps=4, alpha=.15, seeds=16):
    """Virtual query node seeded one-hot, query->top16 historical nodes.

    direct is the first historical hop, one_hop adds ONE historical expansion,
    ppr applies the literal restart recurrence on the same augmented graph.
    Finite-K scores are approximations, never labelled 'converged'.
    """
    m=len(content)
    if transition.shape!=(m,m) or not torch.isfinite(content).all() or not torch.isfinite(transition).all():
        raise ValueError('invalid common graph')
    if (transition<0).any() or not torch.allclose(transition.sum(-1),torch.ones_like(content),atol=1e-5):
        raise ValueError('not stochastic')
    if not 0<alpha<=1 or steps<1 or seeds<1: raise ValueError('invalid propagation')
    ids=stable_topk(content,min(seeds,m));r=torch.zeros_like(content);r[ids]=content[ids].softmax(0)
    if method=='direct': return r
    if method=='one_hop': return alpha*r+(1-alpha)*(transition.T@r)
    if method!='ppr': raise ValueError('unknown method')
    p=content.new_zeros((m+1,m+1));p[0,1:]=r;p[1:,1:]=transition
    seed=content.new_zeros(m+1);seed[0]=1.;pi=seed.clone()
    for _ in range(steps): pi=(1-alpha)*(p.T@pi)+alpha*seed
    return pi[1:]


def evidence_metrics(scores, evidence, ks=(1,2,4,8,16)):
    """Post-selection diagnostic only. Never supplied to autonomous scorers."""
    if not torch.isfinite(scores).all() or (scores<0).any(): raise ValueError('nonnegative finite distribution required')
    probability=scores/scores.sum().clamp_min(1e-30); order=stable_topk(scores,len(scores)).tolist()
    ranks={str(j):order.index(j)+1 for j in evidence}
    return dict(relevant_probability=float(probability[list(evidence)].sum()),ranks=ranks,
        coverage={str(k):len(set(order[:k])&set(evidence))/len(evidence) for k in ks},
        joint={str(k):set(evidence)<=set(order[:k]) for k in ks})
