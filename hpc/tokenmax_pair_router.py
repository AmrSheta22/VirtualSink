"""Token-max candidate generation and a causal, feature-only pair reranker."""
import math
import torch

from late_complement_router import pool_queries,standardize

POLICIES=('semantic_mean_all','ppr_late','max_raw_late','max_cosine_late',
          'pair_raw_late','pair_cosine_late','candidate_oracle_raw_late','oracle_raw_late')
CANDIDATES=16
LATE_START=16


def gather_vectors(vectors,ids):
    """Gather B,G,... indices from B,G,N,D without cross-group indexing."""
    b,g,n,d=vectors.shape;shape=ids.shape
    flat=ids.clamp(0,n-1).reshape(b,g,-1)
    gathered=torch.gather(vectors,2,flat[...,None].expand(-1,-1,-1,d))
    return gathered.reshape(*shape,d)


def rank_pair(ids,relevance,link_scores,link_weight=1.):
    """Choose one unordered pair; links run from newer to older block IDs.

    Relevance is population-standardized over valid candidates. Link scores
    are independently standardized over valid backward pairs. Empty early
    rows retain the direct top2, including -1 padding.
    """
    valid=ids>=0;c=ids.shape[-1]
    if c<2:return ids
    rz=standardize(relevance,valid)
    backward=valid[..., :,None]&valid[...,None,:]&(ids[..., :,None]>ids[...,None,:])
    lz=standardize(link_scores.flatten(-2),backward.flatten(-2)).reshape_as(link_scores)
    score=rz[..., :,None]+rz[...,None,:]+link_weight*lz
    flattened=score.masked_fill(~backward,-torch.inf).flatten(-2)
    winner=flattened.argmax(-1)
    first=torch.div(winner,c,rounding_mode='floor');second=winner%c
    # Stable slot ordering by candidate relevance rank; selection stays a pair.
    positions=torch.stack((torch.minimum(first,second),torch.maximum(first,second)),-1)
    selected=torch.gather(ids,-1,positions)
    return torch.where(backward.flatten(-2).any(-1,keepdim=True),selected,ids[...,:2])


def tokenmax_routes(query,token_keys,pooled_queries,config,*,cosine=False,pair=False,link_weight=1.):
    if query.ndim!=4 or token_keys.ndim!=4 or query.shape!=pooled_queries.shape:
        raise ValueError('expected B,G,M,D query features and B,G,N,D keys')
    if config.remote_blocks!=2 or config.gate!='none':raise ValueError('two ungated slots required')
    b,g,m,d=query.shape;n=token_keys.shape[-2];bs=config.block_size
    if token_keys.shape[:2]!=(b,g) or token_keys.shape[-1]!=d or math.ceil(n/bs)!=m:
        raise ValueError('token/block/group dimensions disagree')
    dtype=torch.float64 if query.dtype==torch.float64 else torch.float32
    q=query.to(dtype);keys=token_keys.to(dtype);pooled=pooled_queries.to(dtype)
    unit_keys=torch.nn.functional.normalize(keys,dim=-1)
    score_keys=unit_keys if cosine else keys
    score_q=torch.nn.functional.normalize(q,dim=-1) if cosine else q
    gap=math.ceil((config.window-1)/bs);count=min(CANDIDATES,m);r=min(2,m)
    offsets=torch.arange(bs,device=q.device);positions=torch.arange(m,device=q.device)
    chosen=[];shortlists=[]
    for start in range(0,m,config.query_batch):
        seeds=positions[start:start+config.query_batch];rows=len(seeds)
        token_score=score_q[...,start:start+rows,:]@score_keys.transpose(-1,-2)
        if not cosine:token_score=token_score/math.sqrt(d)/config.temperature
        pad=(-n)%bs
        scores=torch.nn.functional.pad(token_score,(0,pad),value=-torch.inf).reshape(b,g,rows,m,bs).amax(-1)
        eligible=positions[None,:]<seeds[:,None]-gap
        values,ids=scores.masked_fill(~eligible,-torch.inf).topk(count,-1)
        valid=torch.isfinite(values);ids=ids.masked_fill(~valid,-1)
        direct=ids[...,:r]
        if pair and count>=2:
            candidate_q=gather_vectors(pooled,ids)
            candidate_q=torch.nn.functional.normalize(candidate_q,dim=-1)
            token_ids=ids[...,None]*bs+offsets
            candidate_keys=gather_vectors(unit_keys,token_ids).reshape(b,g,rows,count*bs,d)
            links=(candidate_q@candidate_keys.transpose(-1,-2)).reshape(b,g,rows,count,count,bs)
            key_valid=(ids[...,None]>=0)&(token_ids<n)
            links=links.masked_fill(~key_valid[...,None,:,:],-torch.inf).amax(-1)
            selected=rank_pair(ids,values,links,link_weight)
        else:selected=direct
        chosen.append(selected);shortlists.append(ids)
    remote=torch.cat(chosen,-2);candidates=torch.cat(shortlists,-2)
    return remote,query.new_zeros(remote.shape),dict(candidates=candidates)


def install_features(model,controller):
    handles=[]
    for index,layer in enumerate(model.model.layers):
        attention=layer.self_attn
        def q_hook(module,args,output,attention=attention,index=index):
            b,n,_=output.shape;q=output.view(b,n,attention.heads,attention.head_dim).transpose(1,2)
            q=q.reshape(b,attention.kv_heads,attention.heads//attention.kv_heads,n,attention.head_dim).mean(2)
            controller.set_queries(index,pool_queries(q,attention.temporal_ppr_config.block_size))
        def k_hook(module,args,output,attention=attention,index=index):
            b,n,_=output.shape
            controller.set_keys(index,output.view(b,n,attention.kv_heads,attention.head_dim).transpose(1,2))
        handles.extend([attention.q_proj.register_forward_hook(q_hook),attention.k_proj.register_forward_hook(k_hook)])
    return handles


def make_controller(policy,graph):
    from ppr_distance_router import RouteIntervention
    if policy not in POLICIES:raise ValueError('unknown pair policy')
    class Controller(RouteIntervention):
        def __init__(self):
            super().__init__('semantic',graph);self.pooled=None;self.keys=None;self.q_layer=None;self.k_layer=None
        def begin(self,group):
            super().begin(group);self.pooled=None;self.keys=None;self.q_layer=None;self.k_layer=None
        def set_queries(self,layer,pooled):
            if layer!=len(self.records):raise ValueError('query capture order')
            self.pooled=pooled;self.q_layer=layer
        def set_keys(self,layer,keys):
            if layer!=len(self.records):raise ValueError('key capture order')
            self.keys=keys;self.k_layer=layer
        def __call__(self,q,k,cfg):
            layer=len(self.records);late=layer>=LATE_START
            self.policy='ppr_dyadic_k8' if policy=='ppr_late' and late else 'semantic'
            out=super().__call__(q,k,cfg);candidates=None
            if late and policy not in ['semantic_mean_all','ppr_late']:
                if self.q_layer!=layer or self.k_layer!=layer:raise ValueError('missing current features')
                out=tokenmax_routes(q,self.keys,self.pooled,cfg,cosine='cosine' in policy,pair=policy.startswith('pair_'))
                candidates=out[2].pop('candidates')
                if policy in ['candidate_oracle_raw_late','oracle_raw_late']:
                    selected,bias,stats=out;selected=selected.clone();row=self.group['query_block']
                    wanted=[s['block'] for s in self.group['evidence']]
                    if len(wanted)!=2:raise ValueError('oracle requires two facts')
                    for head,pool in enumerate(candidates[0,:,row,:].detach().cpu().tolist()):
                        if policy=='oracle_raw_late':forced=wanted
                        else:
                            forced=[j for j in wanted if j in pool]
                            forced+=list(j for j in pool if j>=0 and j not in forced)[:2-len(forced)]
                        if len(forced)!=2:raise ValueError('oracle route budget')
                        selected[0,head,row,:]=torch.tensor(forced,device=q.device)
                    out=selected,bias,stats
            row=self.group['query_block'];selected=out[0][0,:,row,:].detach().cpu().tolist()
            wanted={s['block'] for s in self.group['evidence']};gap=math.ceil((cfg.window-1)/cfg.block_size)
            hits=set();recall=[]
            for z in selected:
                valid={j for j in z if j>=0}
                if len(valid)!=sum(j>=0 for j in z) or any(j>=row-gap for j in valid):raise ValueError('invalid remote pair')
                hits.update(valid&wanted);recall.append(len(valid&wanted)/len(wanted))
            self.records[-1].update(selected_by_kv_group=selected,union_hits=sorted(hits),
                mean_group_recall=sum(recall)/len(recall),late_policy=policy,late_active=late)
            if candidates is not None:
                pools=candidates[0,:,row,:].detach().cpu().tolist()
                self.records[-1].update(candidates_by_kv_group=pools,
                    candidate_joint_fraction=sum(wanted<=set(z) for z in pools)/len(pools))
                if policy!='oracle_raw_late' and any(not set(z)<=set(pool) for z,pool in zip(selected,pools)):
                    raise ValueError('selected block outside candidate pool')
            return out
    return Controller()
