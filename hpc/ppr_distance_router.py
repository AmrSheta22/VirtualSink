"""Read-only routing interventions around the original frozen attention kernel."""
from dataclasses import replace
import hashlib
import math
import random
from functools import lru_cache

import torch

POLICIES=('swa192','random','semantic','ppr_local_k8','ppr_dyadic_k1','ppr_dyadic_k8','oracle')
_LOCAL_CACHE={}


@lru_cache(maxsize=8192)
def graph_distance(source,destination,local_blocks=4,dyadic=True):
    if destination>source:return math.inf
    distance=source-destination
    hops=[0]+[distance+1]*distance
    jumps=set(range(1,local_blocks+1))
    if dyadic:jumps.update(1<<p for p in range(max(1,distance.bit_length())))
    for gap in range(1,distance+1):hops[gap]=1+min(hops[gap-j] for j in jumps if j<=gap)
    return hops[distance]


def local_transition(query,landmarks,cfg,historical_edges=None):
    if historical_edges is not None:raise ValueError('local-only ablation cannot accept historical edges')
    b,g,m,d=query.shape;degree=math.ceil(cfg.window/cfg.block_size)
    key=(m,degree,str(query.device),str(query.dtype))
    if key not in _LOCAL_CACHE:
        rows=[[0] if i==0 else list(range(max(0,i-degree),i)) for i in range(m)]
        ids=torch.tensor([row+[0]*(degree-len(row)) for row in rows],device=query.device)
        prior=query.new_tensor([[1/len(row)]*len(row)+[0.]*(degree-len(row)) for row in rows])
        incoming=[[] for _ in range(m)]
        for i,row in enumerate(rows):
            for slot,j in enumerate(row):incoming[j].append(i*degree+slot)
        width=max(map(len,incoming))
        reverse=torch.tensor([r+[0]*(width-len(r)) for r in incoming],device=query.device)
        mask=torch.tensor([[True]*len(r)+[False]*(width-len(r)) for r in incoming],device=query.device)
        ids._ppr_incoming=(reverse,mask);_LOCAL_CACHE[key]=(ids,prior)
    ids,prior=_LOCAL_CACHE[key]
    dtype=torch.float64 if query.dtype==torch.float64 else torch.float32
    logits=(query[..., :,None,:].to(dtype)*landmarks[...,ids,:].to(dtype)).sum(-1)/d**.5
    probability=logits.masked_fill(prior==0,-torch.inf).softmax(-1)
    return ids,(1-cfg.semantic_mix)*prior+cfg.semantic_mix*probability


class RouteIntervention:
    def __init__(self,policy,ppr_module):
        if policy not in POLICIES:raise ValueError('unknown routing policy')
        self.policy=policy;self.module=ppr_module;self.original=ppr_module.route
        self.group=None;self.records=[];self.random_cache={}

    def begin(self,group):self.group=group;self.records=[]

    def random_routes(self,q,cfg):
        b,g,m,_=q.shape;r=min(cfg.remote_blocks,m)
        key=(self.group['base_group'],g,m,str(q.device))
        if key not in self.random_cache:
            salt=int(hashlib.sha256(self.group['base_group'].encode()).hexdigest()[:12],16)
            gap=math.ceil((cfg.window-1)/cfg.block_size)
            rows=[]
            for head in range(g):
                result=[]
                for i in range(m):
                    candidates=list(range(max(0,i-gap)))
                    sample=random.Random(salt+head*100003+i*97).sample(candidates,min(r,len(candidates)))
                    result.append(sample+[-1]*(r-len(sample)))
                rows.append(result)
            self.random_cache[key]=torch.tensor(rows,device=q.device,dtype=torch.long)[None]
        chosen=self.random_cache[key].expand(b,-1,-1,-1)
        return chosen,q.new_zeros(chosen.shape),{}

    def __call__(self,q,k,cfg):
        if self.group is None:raise RuntimeError('set query metadata before attention')
        if self.policy=='swa192':
            out=self.original(q,k,replace(cfg,method='swa',gate='none',window=192))
        elif self.policy=='semantic':out=self.original(q,k,replace(cfg,method='semantic',gate='none'))
        elif self.policy=='random':out=self.random_routes(q,cfg)
        elif self.policy=='oracle':
            b,g,m,_=q.shape;r=min(cfg.remote_blocks,m)
            chosen=torch.full((b,g,m,r),-1,device=q.device,dtype=torch.long)
            row=self.group['query_block'];wanted=[s['block'] for s in self.group['evidence']]
            gap=math.ceil((cfg.window-1)/cfg.block_size)
            if len(wanted)>r or any(j>=row-gap for j in wanted):raise ValueError('invalid oracle evidence')
            for candidate in range(row-gap-1,-1,-1):
                if len(wanted)>=r:break
                if candidate not in wanted:wanted.append(candidate)
            chosen[...,row,:len(wanted)]=torch.tensor(wanted,device=q.device)
            out=(chosen,q.new_zeros(chosen.shape),{})
        elif self.policy=='ppr_local_k8':
            previous=self.module.transition
            try:
                self.module.transition=local_transition
                out=self.original(q,k,replace(cfg,method='ppr',steps=8,gate='none'))
            finally:self.module.transition=previous
        else:
            steps=1 if self.policy=='ppr_dyadic_k1' else 8
            out=self.original(q,k,replace(cfg,method='ppr',steps=steps,gate='none'))
        chosen=out[0][0,:,self.group['query_block'],:].detach().cpu().tolist()
        row=self.group['query_block'];gap=math.ceil((cfg.window-1)/cfg.block_size)
        wanted={s['block'] for s in self.group['evidence']}
        recalls=[];selections=set()
        for selected in chosen:
            valid={j for j in selected if j>=0}
            if any(j>=row-gap for j in valid):raise ValueError('future/window-overlapping remote route')
            if len(valid)!=sum(j>=0 for j in selected):raise ValueError('duplicated remote tile')
            if self.policy=='ppr_local_k8' and any(row-j>8*math.ceil(cfg.window/cfg.block_size) for j in valid):
                raise ValueError('local router escaped its structural horizon')
            if self.policy=='ppr_dyadic_k1' and any(graph_distance(row,j,dyadic=True)>1 for j in valid):
                raise ValueError('one-hop router returned a multi-hop node')
            recalls.append(len(valid&wanted)/len(wanted));selections.update(valid)
        # Empty SWA remote rows still represent all KV head groups.
        self.records.append(dict(selected_by_kv_group=chosen,
            mean_group_recall=sum(recalls)/len(recalls),union_hits=sorted(selections&wanted)))
        if self.policy=='oracle' and any(x!=1 for x in recalls):raise ValueError('oracle missed required blocks')
        return out
