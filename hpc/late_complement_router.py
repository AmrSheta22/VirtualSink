"""Causal, task-agnostic second-block selection from projected model features.

The first block is the original direct-semantic top-1. A completed first block
supplies a mean projected-query vector for a second search. No text, labels,
fact locations, or scoring metadata enter this selector. Scores are routing
scores only; attention gates remain zero.
"""
import math
import torch

POLICIES=('swa192','semantic_all','ppr_all','ppr_late','diverse_late',
          'bridge_late','complement_late','oracle_late')
LATE_START=16
REDUNDANCY_WEIGHT=.5


def pool_queries(query_tokens,block_size):
    if query_tokens.ndim!=4 or query_tokens.shape[-2]<1:raise ValueError('expected B,G,N,D queries')
    n=query_tokens.shape[-2];pad=(-n)%block_size
    padded=torch.nn.functional.pad(query_tokens,(0,0,0,pad))
    pooled=padded.reshape(*query_tokens.shape[:2],-1,block_size,query_tokens.shape[-1]).sum(-2)
    counts=torch.full((pooled.shape[-2],),block_size,device=pooled.device,dtype=pooled.dtype)
    counts[-1]-=pad
    return pooled/counts[:,None]


def standardize(scores,eligible):
    """Population standardization over causal eligible candidates only."""
    count=eligible.sum(-1,keepdim=True).clamp_min(1)
    finite=scores.masked_fill(~eligible,0)
    mean=finite.sum(-1,keepdim=True)/count
    centered=(finite-mean).masked_fill(~eligible,0)
    variance=centered.square().sum(-1,keepdim=True)/count
    return centered/variance.sqrt().clamp_min(1e-6)


def complementary_routes(query,keys,bridge_queries,config,*,bridge=True,diversity=True):
    if query.shape!=keys.shape or query.shape!=bridge_queries.shape or query.ndim!=4:
        raise ValueError('matching B,G,M,D features required')
    if config.remote_blocks!=2 or config.gate!='none':raise ValueError('requires two slots and zero gates')
    b,g,m,d=query.shape;r=min(2,m);gap=math.ceil((config.window-1)/config.block_size)
    dtype=torch.float64 if query.dtype==torch.float64 else torch.float32
    q,k,qb=query.to(dtype),keys.to(dtype),bridge_queries.to(dtype)
    unit_k=torch.nn.functional.normalize(k,dim=-1)
    positions=torch.arange(m,device=q.device);result=[]
    for start in range(0,m,config.query_batch):
        seeds=positions[start:start+config.query_batch]
        eligible=(positions[None,:]<seeds[:,None]-gap)[None,None].expand(b,g,-1,-1)
        scores=q[...,start:start+len(seeds),:]@k.transpose(-1,-2)/math.sqrt(d)/config.temperature
        values,original=scores.masked_fill(~eligible,-torch.inf).topk(r,-1)
        if r==1:
            result.append(original.masked_fill(~torch.isfinite(values),-1));continue
        first=original[...,:1];first_valid=torch.isfinite(values[...,:1])
        # A valid anchor is entirely completed before the current local window.
        pooled=torch.gather(qb,2,first.expand(-1,-1,-1,d))
        anchor_key=torch.gather(unit_k,2,first.expand(-1,-1,-1,d))
        second_score=standardize(scores,eligible)
        if bridge:
            bridge_score=pooled@k.transpose(-1,-2)/math.sqrt(d)/config.temperature
            second_score=second_score+standardize(bridge_score,eligible)
        if diversity:
            redundancy=anchor_key@unit_k.transpose(-1,-2)
            second_score=second_score-REDUNDANCY_WEIGHT*redundancy
        second_eligible=eligible & (positions[None,None,None,:]!=first) & first_valid
        second_value,second=second_score.masked_fill(~second_eligible,-torch.inf).max(-1,keepdim=True)
        first=first.masked_fill(~first_valid,-1)
        second=second.masked_fill(~torch.isfinite(second_value),-1)
        result.append(torch.cat((first,second),-1))
    chosen=torch.cat(result,-2)
    return chosen,query.new_zeros(chosen.shape),{}


def install_query_capture(model,controller):
    """Read q_proj output with a forward hook; never replace model arithmetic."""
    handles=[]
    for index,layer in enumerate(model.model.layers):
        attention=layer.self_attn
        def capture(module,args,output,attention=attention,index=index):
            b,n,_=output.shape
            q=output.view(b,n,attention.heads,attention.head_dim).transpose(1,2)
            q=q.reshape(b,attention.kv_heads,attention.heads//attention.kv_heads,n,attention.head_dim).mean(2)
            controller.set_queries(index,pool_queries(q,attention.temporal_ppr_config.block_size))
        handles.append(attention.q_proj.register_forward_hook(capture))
    return handles


def make_controller(policy,graph):
    from ppr_distance_router import RouteIntervention
    if policy not in POLICIES:raise ValueError('unknown late router')
    class Controller(RouteIntervention):
        def __init__(self):
            super().__init__('semantic',graph);self.name=policy;self.pooled=None;self.query_layer=None
        def begin(self,group):
            super().begin(group);self.pooled=None;self.query_layer=None
        def set_queries(self,index,pooled):
            if index!=len(self.records):raise ValueError('query capture/layer order mismatch')
            self.pooled=pooled;self.query_layer=index
        def __call__(self,q,k,cfg):
            layer=len(self.records)
            self.policy=('swa192' if policy=='swa192' else 'ppr_dyadic_k8'
                if policy=='ppr_all' or policy=='ppr_late' and layer>=LATE_START else 'semantic')
            out=super().__call__(q,k,cfg)
            active=layer>=LATE_START
            if active and policy in ('bridge_late','diverse_late','complement_late'):
                if self.query_layer!=layer or self.pooled is None:raise ValueError('missing completed-block query features')
                replacement=complementary_routes(q,k,self.pooled,cfg,
                    bridge=policy!='diverse_late',diversity=policy!='bridge_late')
                if not torch.equal(replacement[0][...,0],out[0][...,0]):
                    raise ValueError('semantic first anchor changed')
                out=replacement
            elif active and policy=='oracle_late':
                chosen,bias,stats=out;chosen=chosen.clone()
                evidence=[s['block'] for s in self.group['evidence']]
                if len(evidence)!=2:raise ValueError('oracle needs exactly two fact locations')
                row=self.group['query_block'];gap=math.ceil((cfg.window-1)/cfg.block_size)
                if any(j<0 or j>=row-gap for j in evidence):raise ValueError('invalid oracle location')
                chosen[...,row,:]=torch.tensor(evidence,device=q.device)
                out=chosen,bias,stats
            chosen=out[0][0,:,self.group['query_block'],:].detach().cpu().tolist()
            row=self.group['query_block'];gap=math.ceil((cfg.window-1)/cfg.block_size)
            wanted={s['block'] for s in self.group['evidence']};hits=set();recalls=[]
            for z in chosen:
                valid={j for j in z if j>=0}
                if len(valid)!=sum(j>=0 for j in z) or any(j>=row-gap for j in valid):
                    raise ValueError('duplicate, future or local-overlapping tile')
                hits.update(valid&wanted);recalls.append(len(valid&wanted)/len(wanted))
            self.records[-1].update(selected_by_kv_group=chosen,union_hits=sorted(hits),
                mean_group_recall=sum(recalls)/len(recalls),late_policy=policy,late_active=active)
            return out
    return Controller()
