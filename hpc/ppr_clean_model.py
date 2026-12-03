"""Finite-context native-Qwen reference with exact cached answer evaluation.

Context uses the pinned original sparse kernel. Question/suffix interventions
use a portable joint-softmax reference, so feature refresh is truly per token.
This is an accuracy/diagnostic harness, not a serving performance implementation.
"""
import math
import time
import torch

from ppr_clean_router import content_scores,index_keys,stable_topk

DIRECT = ('mean_stale','max_stale','max_refresh','headmax_refresh',
          'quest_refresh','representative_refresh')
CONTROLS = ('full_attention','whole_question_oracle','near_copy','near_full_attention')


def joint_attention(q, k, v, sink_logits, sink_values, query_positions, *, window=None, remote=None):
    """Independent dense/gather reference, B,H,Q,D; shared GQA KV expanded.

    Exact physical-token window, no duplicate keys, optional four virtual sinks.
    Remote shape B,H,Q,R in block IDs. Requires only past completed blocks.
    """
    if (sink_logits is None)!=(sink_values is None):
        raise ValueError('sink logits and values must both be present or absent')
    b,h,n,d=k.shape; outputs=[];masses=[]
    if window is None and remote is None:
        for start in range(0,len(query_positions),32):
            qp=query_positions[start:start+32]
            logits=(q[...,start:start+len(qp),:].float()@k.float().transpose(-1,-2))/math.sqrt(d)
            allowed=torch.arange(n,device=q.device)[None,:]<=qp[:,None]
            logits=logits.masked_fill(~allowed,-torch.inf)
            weights=(logits if sink_logits is None else
                     torch.cat((logits,sink_logits[...,start:start+len(qp),:].float()),-1)).softmax(-1)
            physical=weights[...,:n]
            out=physical@v.float()
            if sink_values is not None:out=out+weights[...,n:]@sink_values.float()
            outputs.append(out.to(q.dtype))
            masses.append(physical.sum(-1))
        return torch.cat(outputs,-2),torch.cat(masses,-1)
    for offset,p in enumerate(query_positions.tolist()):
        if not 0<=p<n: raise ValueError('unavailable query')
        start=0 if window is None else max(0,p-window+1)
        local=torch.arange(start,p+1,device=q.device)
        indices=local.view(1,1,-1).expand(b,h,-1)
        if remote is not None:
            blocks=remote[...,offset,:]
            extra=(blocks[...,None]*32+torch.arange(32,device=q.device)).flatten(-2)
            if (extra<0).any() or (extra>=start).any(): raise ValueError('remote overlaps local/future')
            if any(len(set(row))!=len(row) for row in extra.flatten(0,1).tolist()): raise ValueError('duplicate remote')
            indices=torch.cat((extra,indices),-1)
        keys,values=[t.gather(2,indices[...,None].expand(-1,-1,-1,d)).float() for t in (k,v)]
        logits=(q[...,offset:offset+1,:].float()@keys.transpose(-1,-2))/math.sqrt(d)
        weights=(logits if sink_logits is None else
                 torch.cat((logits,sink_logits[...,offset:offset+1,:].float()),-1)).softmax(-1)
        physical=weights[...,:indices.shape[-1]]
        out=physical@values
        if sink_values is not None:out=out+weights[...,indices.shape[-1]:]@sink_values.float()
        outputs.append(out.to(q.dtype));masses.append(physical.sum(-1))
    return torch.cat(outputs,-2),torch.cat(masses,-1)


class CleanDecoder:
    def __init__(self,model,runtime,policy,question_start,evidence=()):
        if policy not in DIRECT+CONTROLS: raise ValueError('unknown clean policy')
        self.model=model;self.runtime=runtime;self.policy=policy;self.question_start=question_start
        self.evidence=tuple(evidence);self.cache=[];self.trace=[]
        self.timing=dict(router_index_seconds=0.,question_attention_seconds=0.,context_attention_seconds=0.)

    def sink(self,a,q,positions):
        # Full attention is a competence control, outside the SWA sink model.
        if self.policy in ('full_attention','near_full_attention'):return None,None
        from virtualsink.uptraining.alternating_windows import rotate
        coordinate_window=getattr(a,'frozen_position_window',a.window_size)
        qm=rotate(q,positions.clamp(max=coordinate_window-1)+4,a.rope_theta)
        km=rotate(a.frozen_sink_keys,torch.arange(4,device=q.device),a.rope_theta)
        groups=a.heads//a.kv_heads
        values=a.frozen_sink_values[0].repeat_interleave(groups,0)
        return qm.float()@km.repeat_interleave(groups,1).float().transpose(-1,-2)/math.sqrt(a.head_dim),values

    def select(self,a,rawq,rawk,positions,layer):
        groups=a.heads//a.kv_heads; choices=[];diagnostics=[]
        # CUDA synchronization is deliberately included in instrumented timing.
        torch.cuda.synchronize();started=time.monotonic()
        for p in positions.tolist():
            complete=max(0,(p-127)//32)
            if layer<16 and self.policy!='whole_question_oracle':
                complete=max(0,p//32-4)  # pinned context row's candidate mask
            if complete<2: raise ValueError('question has too few remote blocks')
            stale=self.policy in ('mean_stale','max_stale','near_copy') or layer<16
            qp=p//32*32 if stale else p
            query=rawq[0,:,qp:qp+1].reshape(a.kv_heads,groups,1,a.head_dim)
            keys=rawk[0,:,:complete*32]
            if layer<16 or self.policy in ('mean_stale','near_copy'):
                kind='mean';cosine=False;aggregation='mean_query'
            else:
                kind={'quest_refresh':'quest','representative_refresh':'representative'}.get(self.policy,'exact')
                cosine=kind!='quest'
                aggregation='max_score' if self.policy=='headmax_refresh' else 'mean_query'
            historical_q=rawq[0,:,:complete*32].reshape(a.kv_heads,groups,complete*32,a.head_dim).mean(1)
            index=index_keys(keys,kind=kind,queries=historical_q)
            scores=content_scores(query,index,cosine=cosine,aggregation=aggregation,kind=kind)[:,0]
            selected=stable_topk(scores,2)
            # Metadata is used only in the explicitly named oracle intervention.
            if self.policy=='whole_question_oracle':
                if len(self.evidence)!=2 or max(self.evidence)>=complete: raise ValueError('oracle facts unavailable')
                selected=torch.tensor(self.evidence,device=query.device).expand(a.kv_heads,-1)
            choices.append(selected)
            # Record ranks only after autonomous selection. No metadata passed
            # to content_scores/index_keys or any learned policy.
            order=stable_topk(scores,complete)
            diagnostics.append(dict(position=p,query_feature_position=qp,eligible_blocks=complete,
                selected=selected.tolist(),evidence_ranks=[[(order[g]==j).nonzero().item()+1 for j in self.evidence]
                    for g in range(a.kv_heads)],
                evidence_probability=scores.softmax(-1)[:,list(self.evidence)].sum(-1).tolist(),
                evidence_coverage=[len(set(s.tolist())&set(self.evidence))/max(1,len(self.evidence)) for s in selected],
                joint_evidence=[bool(self.evidence) and set(self.evidence)<=set(s.tolist()) for s in selected],
                index_bytes=index.numel()*index.element_size(),
                scanned_vectors=complete*(32 if kind=='exact' else (2 if kind=='quest' else (4 if kind=='representative' else 1))),
                kind=kind,aggregation=aggregation))
        torch.cuda.synchronize();self.timing['router_index_seconds']+=time.monotonic()-started
        self.trace.append(dict(layer=layer,queries=diagnostics))
        return torch.stack(choices,1)[None].repeat_interleave(groups,1)

    def attention(self,a,x,layer,incremental):
        from virtualsink.uptraining.alternating_windows import rotate
        from virtualsink.attention.temporal_ppr import route,block_layout,sparse_attention
        from dataclasses import replace
        b,n,_=x.shape
        q,k,v=[projection(x).view(b,n,-1,a.head_dim).transpose(1,2) for projection in (a.q_proj,a.k_proj,a.v_proj)]
        old=self.cache[layer] if incremental else None
        offset=old[0].shape[-2] if old else 0
        positions=torch.arange(offset,offset+n,device=x.device)
        rawq=torch.cat((old[0],q),-2) if old else q
        rawk=torch.cat((old[1],k),-2) if old else k
        rawv=torch.cat((old[2],v),-2) if old else v
        if incremental:self.cache[layer]=(rawq,rawk,rawv)
        else:self.cache.append((rawq,rawk,rawv))
        sink,sv=self.sink(a,q,positions);groups=a.heads//a.kv_heads
        rq=rotate(q,positions,a.rope_theta)
        rk=rotate(rawk,torch.arange(rawk.shape[-2],device=x.device),a.rope_theta).repeat_interleave(groups,1)
        rv=rawv.repeat_interleave(groups,1)
        if self.policy in ('full_attention','near_full_attention'):
            # Chunked numerical reference; explicitly not optimized dense FA.
            torch.cuda.synchronize();started=time.monotonic()
            out,mass=joint_attention(rq,rk,rv,sink,sv,positions)
            torch.cuda.synchronize();self.timing['context_attention_seconds']+=time.monotonic()-started
            return a.o_proj(out.transpose(1,2).reshape(b,n,-1)),mass
        if incremental:
            remote=self.select(a,rawq,rawk,positions,layer)
            out,mass=joint_attention(rq,rk,rv,sink,sv,positions,window=128,remote=remote)
        else:
            # All methods share the original semantic first-query context path.
            cfg=replace(a.temporal_ppr_config,method='semantic',gate='none')
            router_q=q.reshape(b,a.kv_heads,groups,n,a.head_dim).mean(2)[...,::32,:]
            pad=(-n)%32;padded=torch.nn.functional.pad(k,(0,0,0,pad))
            means=padded.reshape(b,a.kv_heads,-1,32,a.head_dim).sum(-2)
            counts=torch.full((means.shape[-2],),32,device=x.device);counts[-1]-=pad
            means=means/counts[:,None]
            torch.cuda.synchronize();started=time.monotonic()
            remote,gates,_=route(router_q,means,cfg)
            blocks,biases,local_count=block_layout(remote,gates,n,cfg)
            out,mass=sparse_attention(rq,rk,rv,blocks.repeat_interleave(groups,1),
                biases.repeat_interleave(groups,1),local_count,cfg,sink,sv)
            torch.cuda.synchronize();self.timing['context_attention_seconds']+=time.monotonic()-started
            start=self.question_start
            if start<n and (layer>=16 or self.policy=='whole_question_oracle'):
                qp=positions[start:];remote=self.select(a,rawq,rawk,qp,layer)
                torch.cuda.synchronize();started=time.monotonic()
                update,um=joint_attention(rq[...,start:,:],rk,rv,sink[...,start:,:],sv,qp,window=128,remote=remote)
                out[...,start:,:]=update;mass[...,start:]=um
                torch.cuda.synchronize();self.timing['question_attention_seconds']+=time.monotonic()-started
        return a.o_proj(out.transpose(1,2).reshape(b,n,-1)),mass

    @torch.no_grad()
    def run(self,ids,incremental=False):
        if not incremental and self.cache: raise ValueError('prefill twice')
        x=self.model.model.embed_tokens(torch.tensor(ids,device='cuda')[None])
        for i,layer in enumerate(self.model.model.layers):
            update,_=self.attention(layer.self_attn,layer.input_layernorm(x),i,incremental)
            x=x+update;x=x+layer.mlp(layer.post_attention_layernorm(x))
        return self.model.lm_head(self.model.model.norm(x[:,-1])).float()[0]

    def fork(self):
        # Tensors are shared read-only; appends create new tensors, not writes.
        other=CleanDecoder(self.model,self.runtime,self.policy,self.question_start,self.evidence)
        other.cache=self.cache.copy();return other

    def storage_bytes(self):
        return sum(t.numel()*t.element_size() for record in self.cache for t in record)
