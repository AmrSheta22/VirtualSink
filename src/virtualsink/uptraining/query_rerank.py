"""Parameter-free two-hop candidate discovery followed by current-query rereading.

Packed reset blocks only. Stores T*W local probabilities; never constructs P**2
or a T*T candidate matrix. Discrete candidate selection has no gradient; scores
and selected original values retain their normal gradient paths. This prototype
is not a streaming KV cache or an optimized production attention kernel.
"""
import math
import torch


def validate_configuration(eta, bridges, parents):
    if isinstance(eta, bool) or not math.isfinite(eta) or not 0 <= eta <= 1:
        raise ValueError('eta must be finite and in [0,1]')
    for x in (bridges, parents):
        if isinstance(x, bool) or not isinstance(x, int) or x < 1:
            raise ValueError('positive integer bridge and parent counts required')


def discover_candidates(probabilities, positions, window, bridges, parents):
    """Return sorted unique older indices, padded with -1 (B,H,C,R*S).

    The last axis of probabilities is offset0..W-1, including self. Current
    queries choose bridges; each bridge proposes its highest-probability parents
    restricted to positions outside the CURRENT query's local window. Ties use
    smaller offsets (more recent positions), with stable sorting.
    """
    b,h,t,w=probabilities.shape
    if w != window or min(bridges,parents)<1:
        raise ValueError('invalid band or candidate counts')
    r,s=min(bridges,w),min(parents,w)
    offsets=torch.arange(w,device=probabilities.device)
    rows=probabilities[:,:,positions]
    bridge_offsets=torch.sort(rows,dim=-1,descending=True,stable=True).indices[...,:r]
    bridge_indices=positions[None,None,:,None]-bridge_offsets
    bi=torch.arange(b,device=rows.device)[:,None,None,None]
    hi=torch.arange(h,device=rows.device)[None,:,None,None]
    parent_p=probabilities[bi,hi,bridge_indices.clamp(min=0)]
    parent_indices=bridge_indices[...,None]-offsets
    valid=(bridge_indices[...,None]>=0)&(parent_indices>=0)&(parent_indices<positions[None,None,:,None,None]-w+1)
    ranked=parent_p.masked_fill(~valid,-torch.inf)
    selected=torch.sort(ranked,dim=-1,descending=True,stable=True).indices[...,:s]
    indices=parent_indices.gather(-1,selected)
    valid=valid.gather(-1,selected)
    return deduplicate(indices.masked_fill(~valid,-1).flatten(-2))


def deduplicate(indices):
    indices=indices.sort(dim=-1).values
    duplicate=torch.cat((torch.zeros_like(indices[...,:1],dtype=torch.bool),indices[...,1:]==indices[...,:-1]),-1)
    return indices.masked_fill(duplicate,-1).sort(dim=-1,descending=True).values


def adjacent_candidates(positions,window,width,batch,heads):
    """Nearest older positions, giving ordinary W+width SWA when width<=W-1."""
    left=(positions-window-width+1).clamp(min=0)
    indices=left[:,None]+torch.arange(width,device=positions.device)
    valid=(indices<=positions[:,None]-window)&(indices>=(positions-2*(window-1)).clamp(min=0)[:,None])
    return indices.masked_fill(~valid,-1)[None,None].expand(batch,heads,-1,-1)


def discover_block_candidates(probabilities,positions,window,bridges,width):
    """Route one contiguous older block shared by all query heads.

    Score each fixed-width block by mean-over-heads two-hop probability mass
    through the top local bridges. Sum all parent probabilities in the block;
    never use source positions, token labels or additional QK projections.
    Blocks cover the older two-hop band; the last may overlap its predecessor
    so a mature query always reads exactly width UNIQUE positions. Stable ties
    choose the oldest block. Each head then scores the selected original K/V.
    """
    b,h,t,w=probabilities.shape
    if w!=window or width<1 or bridges<1:raise ValueError('invalid block routing configuration')
    offsets=torch.arange(w,device=probabilities.device)
    rows=probabilities[:,:,positions]
    chosen=torch.sort(rows,dim=-1,descending=True,stable=True).indices[...,:min(bridges,w)]
    bridge=positions[None,None,:,None]-chosen
    bridge_mass=rows.gather(-1,chosen).masked_fill(bridge<0,0)
    bi=torch.arange(b,device=rows.device)[:,None,None,None]
    hi=torch.arange(h,device=rows.device)[None,:,None,None]
    parent=probabilities[bi,hi,bridge.clamp(min=0)]
    parent_positions=bridge[...,None]-offsets
    available=(positions-window+1).clamp(min=0,max=max(0,window-1))
    oldest=(positions-2*(window-1)).clamp(min=0)
    starts=[];scores=[]
    for block in range(max(1,(window-2+width)//width)):
        start=oldest+torch.minimum(torch.full_like(positions,block*width),(available-width).clamp(min=0))
        valid=(bridge[...,None]>=0)&(parent_positions>=start[None,None,:,None,None])&(parent_positions<start[None,None,:,None,None]+width)
        valid=valid&(parent_positions>=oldest[None,None,:,None,None])&(parent_positions<=positions[None,None,:,None,None]-window)
        mass=(parent*valid.to(parent.dtype)).sum(-1)
        score=(bridge_mass*mass).sum(-1).mean(1)
        score=score.masked_fill((block*width>=available)[None],-torch.inf)
        starts.append(start);scores.append(score)
    best=torch.stack(scores,-1).argmax(-1)
    starts=torch.stack(starts,-1)[None].expand(b,-1,-1)
    start=starts.gather(-1,best[...,None]).squeeze(-1)
    indices=start[...,None]+torch.arange(width,device=rows.device)
    valid=(available[None,:,None]>0)&(indices<=positions[None,:,None]-window)&(indices>=oldest[None,:,None])
    return indices.masked_fill(~valid,-1)[:,None].expand(-1,h,-1,-1)


def attention_matmul_budget(length,window,chunk_size,remote_width,sinks=4):
    """Issued dot products per head, excluding projections and selection overhead.

    Counts padded/masked entries actually multiplied by this split backend.
    Multiplying the returned QK+AV count by 2*head_dim gives core matmul FLOPs.
    """
    base=sum(min(chunk_size,length-start)*(min(length,start+chunk_size)-max(0,start-window+1))
             for start in range(0,length,chunk_size))
    return dict(qk_dots_per_head=base+length*remote_width,
        av_dots_per_head=base+length*(remote_width+sinks),
        precomputed_sink_qk_dots_per_head=length*sinks,
        valid_physical_edges=sum(min(window,i+1)+min(remote_width,max(0,min(window-1,i-window+1))) for i in range(length)),
        remote_slots_issued=length*remote_width)


def rerank_attention(q,k,v,sink_logits,sink_values,window,chunk_size=32,
                     eta=.1,bridges=8,parents=4,observer=None,oracle_span=None,
                     normalization='anchored',candidate_mode='paths'):
    if normalization not in ('anchored','joint') or candidate_mode not in ('paths','full','block','adjacent'):
        raise ValueError('invalid normalization or candidate mode')
    if normalization=='joint':
        if eta is not None:raise ValueError('joint normalization has no fixed mixture eta')
        validate_configuration(0.,bridges,parents)
    else:validate_configuration(eta,bridges,parents)
    if window is None or window<1 or chunk_size<1 or q.shape!=k.shape or k.shape!=v.shape:
        raise ValueError('matching Q/K/V, finite positive window and chunk required')
    b,h,t,d=q.shape
    output_dtype=v.dtype
    if sink_logits.shape[:3]!=q.shape[:3] or sink_values.shape!=(h,sink_logits.shape[-1],d):
        raise ValueError('invalid frozen sink shapes')
    dtype=torch.float64 if q.dtype==torch.float64 else torch.float32
    with torch.autocast(q.device.type,enabled=False):
        q,k,v=q.to(dtype),k.to(dtype),v.to(dtype)
        bands=[];anchors=[];gates=[];sources=[];base_lses=[]
        offset=torch.arange(window,device=q.device)
        # Compute local QK once, including original frozen sink mass/source once.
        for start in range(0,t,chunk_size):
            end=min(t,start+chunk_size);left=max(0,start-window+1)
            pos=torch.arange(start,end,device=q.device)
            kp=torch.arange(left,end,device=q.device)
            scores=(q[:,:,start:end]@k[:,:,left:end].transpose(-1,-2))*d**-.5
            allowed=(kp[None,:]<=pos[:,None])&(kp[None,:]>=pos[:,None]-window+1)
            scores=scores.masked_fill(~allowed,-torch.inf)
            p=scores.softmax(-1)
            band_indices=pos[:,None]-offset[None,:]
            band=p.gather(-1,(band_indices-left).clamp(min=0)[None,None].expand(b,h,-1,-1))
            bands.append(band.masked_fill((band_indices<0)[None,None],0))
            joint_logits=torch.cat((scores,sink_logits[:,:,start:end].to(dtype)),-1)
            joint=joint_logits.softmax(-1)
            if normalization=='joint':base_lses.append(joint_logits.logsumexp(-1))
            gates.append(joint[...,:len(kp)].sum(-1))
            sources.append(joint[...,len(kp):]@sink_values.to(dtype))
            anchors.append(p@v[:,:,left:end])
        band=torch.cat(bands,-2);anchor=torch.cat(anchors,-2)
        gate=torch.cat(gates,-1);source=torch.cat(sources,-2);outputs=[];output_gates=[]
        base_lse=torch.cat(base_lses,-1) if base_lses else None
        for start in range(0,t,chunk_size):
            end=min(t,start+chunk_size);pos=torch.arange(start,end,device=q.device)
            if candidate_mode=='paths':
                candidates=discover_candidates(band,pos,window,bridges,parents)
            elif candidate_mode=='full':
                # Gate/reference mode: every older position in two-hop support.
                candidates=(pos[:,None]-torch.arange(window,2*window-1,device=q.device))[None,None].expand(b,h,-1,-1)
                candidates=candidates.masked_fill(candidates<0,-1)
            elif candidate_mode=='block':
                candidates=discover_block_candidates(band,pos,window,bridges,bridges*parents)
            else:
                candidates=adjacent_candidates(pos,window,bridges*parents,b,h)
            if oracle_span is not None and end==t:
                lo,hi=oracle_span
                if not 0<=lo<hi<=t or hi-lo>candidates.shape[-1]:
                    raise ValueError('invalid oracle span')
                # Label-position oracle ONLY at the final query, and ONLY within
                # its two-hop support. Never exposes answer labels to selection.
                extra=torch.arange(lo,hi,device=q.device)
                extra=extra[(extra<t-window)&(extra>=t-1-2*(window-1))]
                if extra.numel():
                    candidates=candidates.clone()
                    candidates[:,:,-1,-len(extra):]=extra
                    candidates=deduplicate(candidates)
            valid=candidates>=0;safe=candidates.clamp(min=0)
            bi=torch.arange(b,device=q.device)[:,None,None,None]
            he=torch.arange(h,device=q.device)[None,:,None,None]
            selected_keys=k[bi,he,safe];selected_values=v[bi,he,safe]
            logits=(q[:,:,start:end,None,:]*selected_keys).sum(-1)*d**-.5
            has=valid.any(-1)
            logits=logits.masked_fill(~valid,-torch.inf)
            local=anchor[:,:,start:end]
            if normalization=='joint':
                # Merge partition functions rather than assigning a fixed remote
                # mass or duplicating the frozen source. No dense joint matrix.
                safe_logits=torch.where(has[...,None],logits,torch.zeros_like(logits))
                remote_lse=safe_logits.logsumexp(-1)
                remote_lse=torch.where(has,remote_lse,torch.full_like(remote_lse,-torch.inf))
                base=base_lse[:,:,start:end]
                total=torch.logaddexp(base,remote_lse)
                scale=(base-total).exp()
                weights=(logits-total[...,None]).exp()
                remote=(weights[...,None]*selected_values).sum(-2)
                outputs.append(scale[...,None]*(gate[:,:,start:end,None]*local+source[:,:,start:end])+remote)
                actual_gate=scale*gate[:,:,start:end]+weights.sum(-1)
            else:
                logits=torch.where(has[...,None],logits,torch.zeros_like(logits))
                weights=logits.softmax(-1)*valid.to(dtype)
                remote=(weights[...,None]*selected_values).sum(-2)
                remote=torch.where(has[...,None],remote,local)
                states=(1-eta)*local+eta*remote
                outputs.append(gate[:,:,start:end,None]*states+source[:,:,start:end])
                actual_gate=gate[:,:,start:end]
            output_gates.append(actual_gate)
            if observer is not None:
                observer(pos,candidates.detach(),weights.detach(),actual_gate.detach())
        return torch.cat(outputs,-2).to(output_dtype),torch.cat(output_gates,-1)


def configure_rerank(model,enabled=True,eta=.1,bridges=8,parents=4,observer=None,oracle_span=None):
    validate_configuration(eta,bridges,parents)
    if enabled and any(not hasattr(l.self_attn,'frozen_sink_keys') or l.self_attn.sink_disabled
                       or l.self_attn.diffusion_steps!=1 for l in model.model.layers):
        raise ValueError('reranking requires frozen KV and ordinary one-hop configuration')
    for index,layer in enumerate(model.model.layers):
        a=layer.self_attn
        a.query_rerank=(dict(eta=eta,bridges=bridges,parents=parents,oracle_span=oracle_span,
            observer=None if observer is None else lambda p,c,w,g,i=index:observer(i,p,c,w,g)) if enabled else None)


def configure_joint_rerank(model,bridges=8,parents=4,observer=None,oracle_span=None,candidate_mode='paths'):
    """Compete local, unique remote, and frozen KV in one normalizer; no eta.

    Unlike anchored reranking, this deliberately lets attention scores determine
    physical and virtual mass. Each frozen KV slot is still included exactly once.
    Full candidates are a wider-SWA equivalence gate, not a sparse speed result.
    """
    if candidate_mode not in ('paths','full','block','adjacent'):raise ValueError('invalid candidate mode')
    configure_rerank(model,eta=0.,bridges=bridges,parents=parents,observer=observer,oracle_span=oracle_span)
    for layer in model.model.layers:
        layer.self_attn.query_rerank.update(eta=None,normalization='joint',candidate_mode=candidate_mode)
