"""Fixed-sink SWA reader; remote reads only during question/answer processing.

HF owns the transformer and cache. Gathered SDPA reads the local window and at
most two disjoint historical blocks. No full-attention context path exists here.
"""
from dataclasses import dataclass, field
import types

import torch
import torch.nn.functional as F

ARMS=('local','oracle','direct')


def direct_blocks(query,raw_keys,positions,window=128,block=32):
    """Metadata-free exact token-max cosine, then max over GQA query heads.

    query: [1,H,Q,D], raw_keys: [1,G,N,D]. Stable lower-block-ID tie breaking.
    Exactly TWO global blocks are shared by all heads/KV groups. This keeps
    unique remote reads identical to the oracle, not merely equal per group.
    """
    from ppr_clean_router import content_scores,stable_topk
    g=raw_keys.shape[1];heads=query.shape[1]//g;selected=[];scores=[]
    for offset,p in enumerate(positions.tolist()):
        eligible=max(0,p-window+1)//block
        if eligible<2:raise ValueError('two complete out-of-window blocks required')
        keys=raw_keys[0,:,:eligible*block].reshape(g,eligible,block,-1)
        q=query[0,:,offset:offset+1].reshape(g,heads,1,-1)
        relevance=content_scores(q,keys,cosine=True,aggregation='max_score')[:,0].amax(0)
        selected.append(stable_topk(relevance,2));scores.append(relevance[None].expand(g,-1))
    return torch.stack(selected,0)[None,None].expand(1,query.shape[1],-1,-1),scores


def gathered_attention(q,k,v,sink,sv,positions,window=128,remote=None,block=32,
                       query_chunk=128,observe=None):
    """Causal local + disjoint remote + four original sink slots, one softmax."""
    b,h,t,d=q.shape;n=k.shape[-2];pieces=[]
    if b!=1 or positions.shape!=(t,):raise ValueError('single contiguous sequence required')
    if sink.shape!=(b,h,t,4):raise ValueError('four frozen slots required')
    if remote is not None:
        if remote.shape!=(b,h,t,2):raise ValueError('exactly two remote blocks required')
        ends=(remote+1)*block-1
        if (remote<0).any() or (ends>=positions[None,None,:,None]-window+1).any():
            raise ValueError('remote overlaps local window or future')
        if (remote[...,0]==remote[...,1]).any():raise ValueError('duplicate remote block')
    for start in range(0,t,query_chunk):
        stop=min(t,start+query_chunk);p=positions[start:stop];count=len(p)
        ids=(p[:,None]-torch.arange(window-1,-1,-1,device=q.device)).expand(b,h,-1,-1)
        valid=ids>=0
        if remote is not None:
            extra=(remote[:,:,start:stop,:,None]*block+torch.arange(block,device=q.device)).flatten(-2)
            ids=torch.cat((ids,extra),-1);valid=torch.cat((valid,torch.ones_like(extra,dtype=torch.bool)),-1)
        if (ids>=n).any():raise ValueError('unavailable key')
        gather=ids.clamp_min(0)[...,None].expand(-1,-1,-1,-1,d)
        keys=k[:,:,None].expand(-1,-1,count,-1,-1).gather(3,gather)
        values=v[:,:,None].expand(-1,-1,count,-1,-1).gather(3,gather)
        logits_bias=q.new_zeros(ids.shape).masked_fill(~valid,-torch.inf)
        keys=torch.cat((keys.new_zeros(b,h,count,4,d),keys),-2)
        sink_values=sv[:,:,None].expand(-1,-1,count,-1,-1)
        values=torch.cat((sink_values,values),-2)
        bias=torch.cat((sink[:,:,start:stop],logits_bias),-1).unsqueeze(-2)
        qc=q[:,:,start:stop].unsqueeze(-2)
        output=F.scaled_dot_product_attention(qc,keys,values,attn_mask=bias,dropout_p=0.,scale=d**-.5).squeeze(-2)
        if observe is not None:observe(p,ids,valid,qc,keys,values,bias,output)
        pieces.append(output)
    return torch.cat(pieces,-2)


@dataclass
class ReaderState:
    window:int=128
    block:int=32
    first_layer:int=16
    last_layer:int=24
    question_start:int=0
    evidence:tuple=()
    fact_tokens:tuple=()
    arm:str='local'
    phase:str='context'
    traces:list=field(default_factory=list)
    routing_calls:int=0
    scanned_vectors:int=0
    reconstruction_max_abs:float=0.
    reconstruction_allclose:bool=True

    def reset(self,arm,question_start,evidence,fact_tokens):
        if arm not in ARMS:raise ValueError('unknown reader arm')
        self.arm=arm;self.question_start=question_start;self.evidence=tuple(evidence)
        self.fact_tokens=tuple(fact_tokens);self.phase='question';self.traces=[]
        self.routing_calls=0;self.scanned_vectors=0
        self.reconstruction_max_abs=0.;self.reconstruction_allclose=True


def install_reader(model,prefixes,state):
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb,repeat_kv
    rotary=model.model.rotary_emb
    def forward(a,hidden_states,position_embeddings,attention_mask=None,past_key_value=None,cache_position=None,**kwargs):
        if hidden_states.shape[0]!=1 or cache_position is None or past_key_value is None:
            raise ValueError('single-sequence explicit cached inference required')
        if kwargs.get('output_attentions',False):raise ValueError('unsupported attention output')
        if attention_mask is not None and (attention_mask.ndim not in (2,4) or
            attention_mask.ndim==2 and not bool((attention_mask==1).all())):raise ValueError('padding unsupported')
        b,t,_=hidden_states.shape;d=a.head_dim
        rawq,rawk,v=[p(hidden_states).view(b,t,-1,d).transpose(1,2) for p in (a.q_proj,a.k_proj,a.v_proj)]
        q,k=apply_rotary_pos_emb(rawq,rawk,*position_embeddings)
        raw_cache=getattr(past_key_value,'reader_raw_keys',None)
        if raw_cache is None:raw_cache={};past_key_value.reader_raw_keys=raw_cache
        previous=raw_cache.get(a.layer_idx)
        if (0 if previous is None else previous.shape[-2])!=int(cache_position[0]):raise ValueError('raw cache position mismatch')
        raw_cache[a.layer_idx]=rawk if previous is None else torch.cat((previous,rawk),-2)
        k,v=past_key_value.update(k,v,a.layer_idx,dict(cos=position_embeddings[0],sin=position_embeddings[1],cache_position=cache_position))
        k=repeat_kv(k,a.num_key_value_groups);v=repeat_kv(v,a.num_key_value_groups)
        pk,pv=prefixes[a.layer_idx]
        c,s=rotary(rawq,(cache_position.clamp(max=127)+4)[None])
        pq=apply_rotary_pos_emb(rawq,rawq,c,s)[0]
        c,s=rotary(pk,torch.arange(4,device=q.device)[None]);pk=apply_rotary_pos_emb(pk,pk,c,s)[0]
        sink=(pq@repeat_kv(pk,a.num_key_value_groups).transpose(-1,-2))*a.scaling
        sv=repeat_kv(pv,a.num_key_value_groups)
        target=cache_position>=state.question_start
        if bool(target.any()) and not bool(target.all()):raise ValueError('split context and question explicitly')
        remote=None;relevance=None
        if bool(target.all()) and state.first_layer<=a.layer_idx<state.last_layer and state.arm!='local':
            if state.arm=='direct':
                remote,relevance=direct_blocks(rawq,raw_cache[a.layer_idx],cache_position,state.window,state.block)
                state.routing_calls+=t
                state.scanned_vectors+=sum(max(0,p-state.window+1)//state.block*state.block*rawk.shape[1]*(rawq.shape[1]//rawk.shape[1]) for p in cache_position.tolist())
            else:
                if len(set(state.evidence))!=2:raise ValueError('oracle requires two distinct evidence blocks')
                remote=torch.tensor(state.evidence,device=q.device).expand(1,q.shape[1],t,2)
        observing=state.phase in ('question','generation') and bool(target.all())
        selections={}
        if observing and remote is not None:
            from ppr_clean_router import stable_topk
            for offset,p in enumerate(cache_position.tolist()):
                chosen=remote[0,::a.num_key_value_groups,offset].tolist()
                item=dict(position=p,selected=chosen,eligible_blocks=max(0,p-state.window+1)//state.block)
                if relevance is not None:
                    scores=relevance[offset];order=stable_topk(scores,scores.shape[-1])
                    item.update(evidence_ranks=[[(r==j).nonzero().item()+1 for j in state.evidence] for r in order],
                        evidence_probability=scores.softmax(-1)[:,list(state.evidence)].sum(-1).tolist())
                item['evidence_coverage']=[len(set(c)&set(state.evidence))/2 for c in chosen]
                item['joint_evidence']=[set(state.evidence)<=set(c) for c in chosen]
                selections[p]=item
        def observe(positions,ids,valid,qc,keys,values,bias,actual):
            weights=(qc@keys.transpose(-1,-2)*a.scaling+bias).softmax(-1).squeeze(-2)
            expected=(weights.unsqueeze(-2)@values).squeeze(-2)
            error=(expected-actual).abs()
            state.reconstruction_max_abs=max(state.reconstruction_max_abs,float(error.max()))
            state.reconstruction_allclose &= bool((error<=1e-4+1e-4*expected.abs()).all())
            if not torch.isfinite(actual).all():raise ValueError('nonfinite sparse attention')
            facts=torch.isin(ids,torch.tensor(state.fact_tokens,device=q.device))&valid
            evidence_mass=(weights[...,4:]*facts).sum(-1)
            state.traces.append(dict(layer=a.layer_idx,phase=state.phase,positions=positions.tolist(),
                sink_mass=weights[...,:4].sum(-1)[0].detach().cpu().tolist(),
                evidence_mass=evidence_mass[0].detach().cpu().tolist(),
                selections=[selections[int(p)] for p in positions if int(p) in selections]))
        out=gathered_attention(q,k,v,sink,sv,cache_position,state.window,remote,state.block,
                               observe=observe if observing else None)
        return a.o_proj(out.transpose(1,2).reshape(b,t,-1).contiguous()),None
    for layer in model.model.layers:layer.self_attn.forward=types.MethodType(forward,layer.self_attn)
