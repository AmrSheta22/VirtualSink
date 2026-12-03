"""Independent Qwen2/Hugging Face + SDPA reference for frozen virtual KV.

Does NOT import native decoder, CleanDecoder, routing, rotate, frozen_scores,
or joint_attention. HF owns the transformer, RoPE and DynamicCache. Only the
four virtual KV logits require an attention adapter, independently represented
as zero-key SDPA slots with additive logits. Ordinary HF is the no-sink bridge.
Pinned execution version: transformers4.51.3, torch2.6.0+cu124, FP32.
"""
import copy
import hashlib
import math
import types

import torch
import torch.nn.functional as F


def shared_state_digest(model):
    digest=hashlib.sha256()
    for name,tensor in model.state_dict().items():
        digest.update(name.encode());digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_hf_from_native(native):
    from transformers import Qwen2Config,Qwen2ForCausalLM
    config=Qwen2Config(**vars(native.config))
    if config.rope_scaling or config.use_sliding_window or config.attention_dropout:
        raise ValueError('reference supports ordinary RoPE, full attention, zero dropout')
    config.sliding_window=None
    config._attn_implementation='sdpa'
    model=Qwen2ForCausalLM(config).float().eval().requires_grad_(False)
    expected=model.state_dict();actual=native.state_dict()
    if set(expected)-set(actual):raise ValueError('native is missing HF state tensors')
    extra=set(actual)-set(expected)
    allowed=('.sink_w','.sink_b','.frozen_sink_keys','.frozen_sink_values')
    if any(not n.endswith(allowed) for n in extra):raise ValueError('unexplained native tensors')
    state={n:actual[n].detach().cpu() for n in expected}
    for n,t in state.items():
        if t.shape!=expected[n].shape or t.dtype!=expected[n].dtype or not torch.isfinite(t).all():
            raise ValueError('HF/native state mismatch: '+n)
    model.load_state_dict(state,strict=True)
    digest=hashlib.sha256()
    for n,t in model.state_dict().items():
        if not torch.equal(t,state[n]):raise ValueError('HF weight copy mismatch: '+n)
        digest.update(n.encode());digest.update(t.contiguous().numpy().tobytes())
    model=model.to(next(native.parameters()).device)
    return model,dict(shared_hf_state_tensors=len(expected),native_only_tensors=sorted(extra),
                      shared_state_sha256=digest.hexdigest())


def install_reference(model,prefixes=None,coordinate_window=128,query_chunk=64):
    """None prefixes means ordinary causal SDPA, for the untouched-HF bridge.

    Prefixes are RAW immutable K/V, [1,G,4,D]. Sinks have their own clamped query
    coordinates; actual historical tokens retain ordinary absolute RoPE.
    All inputs here are single, unpadded sequences with contiguous positions.
    """
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb,repeat_kv
    if query_chunk<1 or coordinate_window<1:raise ValueError('invalid reference configuration')
    if prefixes is not None and len(prefixes)!=len(model.model.layers):raise ValueError('wrong prefix count')
    rotary=model.model.rotary_emb
    def forward(a,hidden_states,position_embeddings,attention_mask=None,past_key_value=None,
                cache_position=None,**kwargs):
        if hidden_states.shape[0]!=1 or kwargs.get('output_attentions',False):
            raise ValueError('single-sequence logits reference only')
        if cache_position is None:raise ValueError('explicit HF cache positions required')
        if attention_mask is not None:
            # HF may supply its own causal4D mask. Padding/other visibility is
            # outside this comparison, and must never be silently ignored.
            if attention_mask.ndim not in (2,4):raise ValueError('unsupported attention mask')
            if attention_mask.ndim==2 and not bool((attention_mask==1).all()):raise ValueError('padded input')
        b,t,_=hidden_states.shape;d=a.head_dim
        q,k,v=[projection(hidden_states).view(b,t,-1,d).transpose(1,2)
               for projection in (a.q_proj,a.k_proj,a.v_proj)]
        raw_q=q
        q,k=apply_rotary_pos_emb(q,k,*position_embeddings)
        if past_key_value is not None:
            k,v=past_key_value.update(k,v,a.layer_idx,
                dict(cos=position_embeddings[0],sin=position_embeddings[1],cache_position=cache_position))
        k=repeat_kv(k,a.num_key_value_groups);v=repeat_kv(v,a.num_key_value_groups)
        h=q.shape[1];n=k.shape[-2]
        sink=None
        if prefixes is not None:
            pk,pv=prefixes[a.layer_idx]
            if pk.shape!=(1,model.config.num_key_value_heads,4,d) or pv.shape!=pk.shape:
                raise ValueError('wrong immutable prefix shape')
            qpos=cache_position.clamp(max=coordinate_window-1)+4
            qcos,qsin=rotary(raw_q,qpos[None])
            pq=apply_rotary_pos_emb(raw_q,raw_q,qcos,qsin)[0]
            kcos,ksin=rotary(pk,torch.arange(4,device=pk.device)[None])
            pk=apply_rotary_pos_emb(pk,pk,kcos,ksin)[0]
            sink=torch.einsum('bhqd,bhkd->bhqk',pq,repeat_kv(pk,a.num_key_value_groups))*a.scaling
            k=torch.cat((k.new_zeros(b,h,4,d),k),-2)
            v=torch.cat((repeat_kv(pv,a.num_key_value_groups),v),-2)
        key_positions=torch.arange(n,device=q.device)
        pieces=[]
        for start in range(0,t,query_chunk):
            stop=min(t,start+query_chunk)
            allowed=key_positions[None,:]<=cache_position[start:stop,None]
            bias=torch.zeros((1,h,stop-start,n),device=q.device,dtype=q.dtype)
            bias=bias.masked_fill(~allowed,-torch.inf)
            if sink is not None:bias=torch.cat((sink[...,start:stop,:],bias),-1)
            pieces.append(F.scaled_dot_product_attention(q[...,start:stop,:],k,v,
                attn_mask=bias,dropout_p=0.,is_causal=False,scale=a.scaling))
        out=torch.cat(pieces,-2).transpose(1,2).reshape(b,t,-1).contiguous()
        return a.o_proj(out),None
    for layer in model.model.layers:
        a=layer.self_attn
        if not hasattr(a,'_independent_original_forward'):a._independent_original_forward=a.forward
        a.forward=types.MethodType(forward,a)


def restore_hf(model):
    for layer in model.model.layers:
        a=layer.self_attn
        if hasattr(a,'_independent_original_forward'):a.forward=a._independent_original_forward


class HFDecoder:
    """Uses the actual HF transformer/cache; no reimplemented decoder loop."""
    def __init__(self,model):self.model=model;self.cache=None

    @torch.no_grad()
    def run(self,ids,incremental=False):
        if incremental!=(self.cache is not None):raise ValueError('incorrect HF cache use')
        output=self.model.model(input_ids=torch.tensor(ids,device=next(self.model.parameters()).device)[None],
            past_key_values=self.cache,use_cache=True,output_attentions=False,return_dict=True)
        self.cache=output.past_key_values
        return self.model.lm_head(output.last_hidden_state[0,-1]).float()

    def fork(self):
        other=HFDecoder(self.model);other.cache=copy.deepcopy(self.cache);return other


class Capture:
    """Comparable last-token layer boundaries from each independent stack."""
    def __init__(self,model):
        self.values={};self.handles=[]
        for i,layer in enumerate(model.model.layers):
            for name,module in [('input',layer.input_layernorm),('after_attention',layer.post_attention_layernorm)]:
                def hook(module,args,key=(i,name)):
                    self.values[key]=args[0][0,-1].detach().float().cpu()
                self.handles.append(module.register_forward_pre_hook(hook))
    def reset(self):self.values={}
    def close(self):
        for h in self.handles:h.remove()


def compare_logits(actual,reference,atol=1e-4,rtol=1e-4,target=None):
    a=actual.detach().double().cpu();r=reference.detach().double().cpu()
    if a.shape!=r.shape or not torch.isfinite(a).all() or not torch.isfinite(r).all():
        raise ValueError('shape/nonfinite logits')
    error=(a-r).abs();tolerance=atol+rtol*r.abs()
    av=int(a.argmax());rv=int(r.argmax());top=r.topk(2).values
    la=a.log_softmax(0);lr=r.log_softmax(0)
    kl=float((lr.exp()*(lr-la)).sum())
    if kl < -1e-10:raise ValueError('invalid KL')
    row=dict(max_abs=float(error.max()),rms=float(error.square().mean().sqrt()),
        outside_tolerance=int((error>tolerance).sum()),max_scaled_error=float((error/tolerance).max()),
        allclose=bool((error<=tolerance).all()),argmax_match=av==rv,actual_argmax=av,reference_argmax=rv,
        reference_margin=float(top[0]-top[1]),kl_reference_to_actual=max(0.,kl))
    if target is not None:
        row.update(target=target,actual_target_nll=float(-la[target]),reference_target_nll=float(-lr[target]),
            target_nll_delta=float(lr[target]-la[target]),reference_target_rank=int((r>r[target]).sum())+1)
    return row


def compare_layers(actual,reference,atol=1e-4,rtol=1e-4):
    if set(actual)!=set(reference):raise ValueError('different captured layer boundaries')
    result=[]
    order={'input':0,'after_attention':1}
    for (layer,boundary),a in sorted(actual.items(),key=lambda item:(item[0][0],order[item[0][1]])):
        r=reference[(layer,boundary)]
        if not torch.isfinite(a).all() or not torch.isfinite(r).all():raise ValueError('nonfinite captured state')
        error=(a-r).abs();close=bool((error<=atol+rtol*r.abs()).all())
        result.append(dict(layer=layer,boundary=boundary,max_abs=float(error.max()),allclose=close))
    return result
