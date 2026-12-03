"""Observed sink/evidence mass and fixed, causal virtual-KV interventions.

HF owns the transformer/RoPE/cache. SDPA computes actual attention. Explicit
weights are reconstructed only for question/generation queries, without changing
the returned activations. No full N-by-N attention matrix is retained.
"""
import types
import torch
import torch.nn.functional as F

MODES=('clamped','zero_value','absolute','off')


def attention_measurements(q,k,v,sink_logits,sink_values,groups,actual_output=None,real_logits=None):
    """B,H,Q,D real Q/K/V; logits already causally masked. Testable primitive.

    groups maps names to actual key-token indices. Return head/query arrays,
    reconstructing one joint softmax. For off, actual sink mass is exactly zero.
    """
    logits=q@k.transpose(-1,-2)/(q.shape[-1]**.5) if real_logits is None else real_logits
    real_weights=logits.softmax(-1);real_out=real_weights@v
    if sink_logits is None:
        mass=logits.new_zeros(logits.shape[:-1]);injection=torch.zeros_like(real_out);expected=real_out
        actual_real=real_weights;real_mass=torch.ones_like(mass)
    else:
        total=torch.cat((sink_logits,logits),-1).softmax(-1)
        mass=total[...,:4].sum(-1)
        actual_real=total[...,4:];real_mass=actual_real.sum(-1)
        injection=total[...,:4]@sink_values
        expected=total[...,4:]@v+injection
    result=dict(sink_mass=mass,real_mass=real_mass,conditional_real_output_norm=real_out.norm(dim=-1),
        injection_norm=injection.norm(dim=-1),dilution_norm=((1-real_mass)[...,None]*real_out).norm(dim=-1),
        expected_output_norm=expected.norm(dim=-1))
    for name,ids in groups.items():
        conditional=real_weights[...,ids].sum(-1) if len(ids) else mass.new_zeros(mass.shape)
        result['real_conditional_'+name]=conditional
        result['actual_'+name]=actual_real[...,ids].sum(-1) if len(ids) else mass.new_zeros(mass.shape)
    result['mass_identity_max_error']=float((real_mass[...,None]*real_out+injection-expected).abs().max())
    if actual_output is not None:
        if not torch.isfinite(actual_output).all():raise ValueError('nonfinite actual attention output')
        error=(actual_output-expected).abs();result['reconstruction_max_abs']=float(error.max())
        result['reconstruction_allclose']=bool((error<=1e-4+1e-4*expected.abs()).all())
    return result


class Observer:
    def __init__(self):self.reset(0,{})
    def reset(self,question_start,groups):
        self.question_start=question_start;self.groups=groups;self.phase='prefill';self.records=[]
    def accept(self,layer,positions,q,k,v,sink,sv,out,shadow_clamp,shadow_absolute):
        if self.phase not in ('prefill','generation'):return
        take=torch.nonzero(positions>=self.question_start).flatten()
        if not len(take):return
        selected_pos=positions[take];qc=q[:,:,take];logits=qc@k.transpose(-1,-2)/(q.shape[-1]**.5)
        allowed=torch.arange(k.shape[-2],device=q.device)[None,:]<=selected_pos[:,None]
        # Explicit weights only for observed rows; future real keys are masked.
        logits=logits.masked_fill(~allowed,-torch.inf)
        active=None if sink is None else sink[:,:,take]
        actual=out[:,:,take]
        measured=attention_measurements(qc,k,v,active,sv,self.groups,actual,real_logits=logits)
        metadata={key:measured.pop(key) for key in ('reconstruction_max_abs','reconstruction_allclose','mass_identity_max_error')}
        arrays=measured
        zreal=logits.logsumexp(-1)
        for name,s in [('clamped',shadow_clamp),('absolute',shadow_absolute)]:
            zgap=s[:,:,take].logsumexp(-1)-zreal
            arrays['matched_state_'+name+'_sink_mass']=zgap.sigmoid()
        for value in arrays.values():
            if not torch.isfinite(value).all():raise ValueError('nonfinite measured attention')
        self.records.append(dict(layer=layer,phase=self.phase,positions=selected_pos.cpu().tolist(),
            arrays={name:value[0].detach().float().cpu().numpy() for name,value in arrays.items()},
            **metadata))


def install_measured(model,prefixes,mode,observer,query_chunk=64):
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb,repeat_kv
    if mode not in MODES:raise ValueError('unknown sink intervention')
    rotary=model.model.rotary_emb
    def forward(a,hidden_states,position_embeddings,attention_mask=None,past_key_value=None,cache_position=None,**kwargs):
        if hidden_states.shape[0]!=1 or cache_position is None or kwargs.get('output_attentions',False):
            raise ValueError('single unpadded cached reference only')
        if attention_mask is not None and (attention_mask.ndim not in (2,4) or
            attention_mask.ndim==2 and not bool((attention_mask==1).all())):raise ValueError('unsupported/padded mask')
        b,t,_=hidden_states.shape;d=a.head_dim
        q,k,v=[p(hidden_states).view(b,t,-1,d).transpose(1,2) for p in (a.q_proj,a.k_proj,a.v_proj)]
        raw=q;q,k=apply_rotary_pos_emb(q,k,*position_embeddings)
        if past_key_value is not None:
            k,v=past_key_value.update(k,v,a.layer_idx,dict(cos=position_embeddings[0],sin=position_embeddings[1],cache_position=cache_position))
        k=repeat_kv(k,a.num_key_value_groups);v=repeat_kv(v,a.num_key_value_groups);real_k,real_v=k,v
        pk,pv=prefixes[a.layer_idx]
        kc,ks=rotary(pk,torch.arange(4,device=q.device)[None])
        rotated=repeat_kv(apply_rotary_pos_emb(pk,pk,kc,ks)[0],a.num_key_value_groups)
        def sink_logits(pos):
            c,s=rotary(raw,pos[None]);pq=apply_rotary_pos_emb(raw,raw,c,s)[0]
            return torch.einsum('bhqd,bhkd->bhqk',pq,rotated)*a.scaling
        clamped=sink_logits(cache_position.clamp(max=127)+4)
        absolute=None
        observing=observer.phase in ('prefill','generation')
        if observing or mode=='absolute':absolute=sink_logits(cache_position+4)
        active=None if mode=='off' else (absolute if mode=='absolute' else clamped)
        sv=repeat_kv(torch.zeros_like(pv) if mode=='zero_value' else pv,a.num_key_value_groups)
        h=q.shape[1];n=k.shape[-2]
        if active is not None:
            k=torch.cat((k.new_zeros(b,h,4,d),k),-2);v=torch.cat((sv,v),-2)
        pieces=[];key_positions=torch.arange(n,device=q.device)
        for start in range(0,t,query_chunk):
            end=min(t,start+query_chunk)
            allowed=key_positions[None,:]<=cache_position[start:end,None]
            bias=q.new_zeros((b,h,end-start,n)).masked_fill(~allowed,-torch.inf)
            if active is not None:bias=torch.cat((active[...,start:end,:],bias),-1)
            pieces.append(F.scaled_dot_product_attention(q[...,start:end,:],k,v,attn_mask=bias,dropout_p=0.,is_causal=False,scale=a.scaling))
        output=torch.cat(pieces,-2)
        if observing:observer.accept(a.layer_idx,cache_position,q,real_k,real_v,active,sv,output,clamped,absolute)
        return a.o_proj(output.transpose(1,2).reshape(b,t,-1).contiguous()),None
    for layer in model.model.layers:layer.self_attn.forward=types.MethodType(forward,layer.self_attn)


def evidence_groups(unit,cell,label,tokenizer,rendered):
    """Exact token groups; near-copy offsets are from the combined encoding."""
    from ppr_clean_benchmark import records
    relation,value,_=records(unit['family'],unit['entity'],unit['bridge'],unit['answer_texts'][label],unit.get('readout','legacy'))
    spans={e['kind']:e for e in rendered['evidence']};groups={}
    for kind,text in [('relation',relation),('value',value)]:
        encoded=tokenizer.encode(text,add_special_tokens=False);span=spans[kind]
        if rendered['input_ids'][span['start']:span['end']]!=encoded.ids:raise ValueError('far evidence token mismatch')
        groups['far_'+kind]=list(range(span['start'],span['end']))
        if kind=='value':
            a=text.rindex(unit['answer_texts'][label]);b=a+len(unit['answer_texts'][label])
            groups['far_answer']=[span['start']+i for i,(start,end) in enumerate(encoded.offsets) if start<b and end>a]
    groups['far_blocks']=sorted({p for e in spans.values() for p in range(e['block']*32,(e['block']+1)*32)})
    groups.update(near_relation=[],near_value=[],near_answer=[])
    # materialize records the access condition explicitly for this diagnostic.
    if rendered.get('near_copy',False):
        text=relation+value;encoded=tokenizer.encode(text,add_special_tokens=False)
        start=cell['query_start']-len(encoded.ids)
        if rendered['input_ids'][start:cell['query_start']]!=encoded.ids:raise ValueError('near copy token mismatch')
        boundary=len(relation)
        groups['near_relation']=[start+i for i,(a,b) in enumerate(encoded.offsets) if a<boundary and b>0]
        groups['near_value']=[start+i for i,(a,b) in enumerate(encoded.offsets) if a<len(text) and b>boundary]
        a=boundary+value.rindex(unit['answer_texts'][label]);b=a+len(unit['answer_texts'][label])
        groups['near_answer']=[start+i for i,(c,d) in enumerate(encoded.offsets) if c<b and d>a]
    groups['evidence_union']=sorted(set(groups['far_relation']+groups['far_value']+groups['near_relation']+groups['near_value']))
    groups['answer_union']=sorted(set(groups['far_answer']+groups['near_answer']))
    if not groups['far_answer'] or any(p>=cell['query_start'] for ids in groups.values() for p in ids):
        raise ValueError('evidence groups missing answer or include future question tokens')
    return groups


def save_trace(observer,path):
    import numpy as np
    grouped={}
    for record in observer.records:grouped.setdefault(record['layer'],[]).append(record)
    names=next(iter(observer.records))['arrays'].keys()
    arrays={name:[] for name in names};positions=None;phases=None
    for layer,records in sorted(grouped.items()):
        pos=np.concatenate([r['positions'] for r in records]);phase=np.concatenate([np.full(len(r['positions']),0 if r['phase']=='prefill' else 1) for r in records])
        if positions is None:positions=pos;phases=phase
        elif not np.array_equal(pos,positions) or not np.array_equal(phase,phases):raise ValueError('layer query traces disagree')
        for name in names:arrays[name].append(np.concatenate([r['arrays'][name] for r in records],axis=1))
    arrays={name:np.stack(value) for name,value in arrays.items()}
    if any(not np.isfinite(v).all() for v in arrays.values()):raise ValueError('nonfinite trace arrays')
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,positions=positions,phases=phases,**arrays)
    masks={'question':phases==0,'last_question':np.arange(len(phases))==np.nonzero(phases==0)[0][-1],'generation':phases==1}
    summary={scope:{name:float(value[:,:,mask].mean()) if mask.any() else None for name,value in arrays.items()} for scope,mask in masks.items()}
    summary.update(shape=list(next(iter(arrays.values())).shape),queries=len(positions),
        reconstruction_max_abs=max(r['reconstruction_max_abs'] for r in observer.records),
        reconstruction_allclose=all(r['reconstruction_allclose'] for r in observer.records),
        mass_identity_max_error=max(r['mass_identity_max_error'] for r in observer.records))
    return summary
