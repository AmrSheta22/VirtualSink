import copy
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
isolated=ROOT/'artifacts/ppr-hf451-libs'
if isolated.exists():sys.path.insert(0,str(isolated))
sys.path.insert(0,str(ROOT/'hpc'))

import pytest
import torch
import transformers
from transformers import Qwen2Config,Qwen2ForCausalLM
from ppr_hf_reference import install_reference,restore_hf,HFDecoder,compare_logits,compare_layers,Capture,load_hf_from_native


def tiny():
    assert transformers.__version__=='4.51.3','Use the pinned HF runtime for this audit'
    torch.manual_seed(17)
    config=Qwen2Config(vocab_size=48,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
        num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=128,rope_theta=10000.,
        use_sliding_window=False,sliding_window=None)
    config._attn_implementation='sdpa'
    return Qwen2ForCausalLM(config).float().eval().requires_grad_(False)


def test_no_sink_adapter_matches_untouched_hf_and_cache():
    model=tiny();ids=[1,2,3,4,5,6,7]
    original=HFDecoder(model);expected=original.run(ids);expected_next=original.run([8],True)
    install_reference(model,query_chunk=3)
    actual=HFDecoder(model);torch.testing.assert_close(actual.run(ids),expected,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(actual.run([8],True),expected_next,atol=1e-6,rtol=1e-5)
    restore_hf(model)
    torch.testing.assert_close(HFDecoder(model).run(ids),expected,atol=0,rtol=0)


def test_native_to_hf_state_copy_is_exact_and_excludes_only_sink_state():
    sys.path.insert(0,str(ROOT/'src'))
    from virtualsink.uptraining.native import NativeLM
    native=NativeLM(tiny().config.to_dict())
    hf,identity=load_hf_from_native(native)
    assert identity['shared_hf_state_tensors']==len(hf.state_dict())
    assert all(n.endswith(('.sink_w','.sink_b')) for n in identity['native_only_tensors'])
    for n,t in hf.state_dict().items():torch.testing.assert_close(t,native.state_dict()[n],atol=0,rtol=0)


def test_nonzero_virtual_sinks_against_independent_dense_formula():
    model=tiny();torch.manual_seed(4)
    prefixes=[(torch.randn(1,1,4,8),torch.randn(1,1,4,8)) for _ in range(2)]
    install_reference(model,prefixes,coordinate_window=3,query_chunk=2)
    a=model.model.layers[0].self_attn;x=torch.randn(1,7,16);pos=torch.arange(7)
    pe=model.model.rotary_emb(x,pos[None])
    actual=a(hidden_states=x,position_embeddings=pe,cache_position=pos)[0]
    q,k,v=[p(x).view(1,7,-1,8).transpose(1,2) for p in (a.q_proj,a.k_proj,a.v_proj)]
    def rot(t,p):
        inv=10000.**(-torch.arange(0,8,2).float()/8)
        phase=torch.cat((p[:,None]*inv,p[:,None]*inv),-1)[None,None]
        return t*phase.cos()+torch.cat((-t[...,4:],t[...,:4]),-1)*phase.sin()
    kr=rot(k,pos).repeat_interleave(2,1);vr=v.repeat_interleave(2,1)
    real=(rot(q,pos)@kr.transpose(-1,-2))/(8**.5)
    real=real.masked_fill(pos[None,:]>pos[:,None],-torch.inf)
    pk,pv=prefixes[0]
    sinks=rot(q,pos.clamp(max=2)+4)@rot(pk,torch.arange(4)).repeat_interleave(2,1).transpose(-1,-2)/(8**.5)
    w=torch.cat((real,sinks),-1).softmax(-1)
    expected=w[...,:7]@vr+w[...,7:]@pv.repeat_interleave(2,1)
    expected=a.o_proj(expected.transpose(1,2).reshape(1,7,16))
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)


def test_sink_enabled_cached_vs_packed_and_future_invariance():
    model=tiny();prefix=[(torch.randn(1,1,4,8),torch.randn(1,1,4,8)) for _ in range(2)]
    install_reference(model,prefix,coordinate_window=3,query_chunk=2)
    ids=[1,2,3,4,5,6,7,8]
    decoder=HFDecoder(model);decoder.run(ids[:5])
    for token in ids[5:]:last=decoder.run([token],True)
    torch.testing.assert_close(last,HFDecoder(model).run(ids),atol=1e-6,rtol=1e-5)
    with torch.no_grad():
        a=model.model(torch.tensor([ids]),use_cache=False).last_hidden_state
        ids[-2:]=[23,24]
        b=model.model(torch.tensor([ids]),use_cache=False).last_hidden_state
    torch.testing.assert_close(a[:,:6],b[:,:6],atol=0,rtol=0)


def test_hf_cache_forks_are_isolated():
    model=tiny();install_reference(model)
    base=HFDecoder(model);base.run([1,2,3,4]);a=base.fork();b=base.fork()
    out=a.run([5],True)
    assert base.cache.get_seq_length()==4 and b.cache.get_seq_length()==4
    torch.testing.assert_close(out,b.run([5],True),atol=0,rtol=0)


def test_discrepancies_nan_and_layer_capture_are_not_hidden():
    ref=torch.tensor([1.,2.,3.]);actual=torch.tensor([1.,4.,3.])
    result=compare_logits(actual,ref,target=2)
    assert not result['allclose'] and not result['argmax_match'] and result['outside_tolerance']==1
    assert result['max_abs']==2 and result['reference_margin']==1
    with pytest.raises(ValueError):compare_logits(torch.tensor([float('nan'),2.,3.]),ref)
    model=tiny();cap=Capture(model);HFDecoder(model).run([1,2,3])
    assert len(cap.values)==4 and all(r['allclose'] for r in compare_layers(cap.values,cap.values))
    bad=dict(cap.values);bad[(0,'input')]=bad[(0,'input')]+1
    assert not compare_layers(bad,cap.values)[0]['allclose']
    cap.close()


def test_report_cannot_hide_output_disagreement_or_nan():
    from report_ppr_hf_audit import aggregate
    m=dict(allclose=True,argmax_match=True,max_abs=0.,outside_tolerance=0,kl_reference_to_actual=0.,native_replays_archived=True)
    row=dict(background='b',prefill=m,generation_comparisons=[dict(m)],candidate_token_comparisons=[[dict(m)]],
        long_cache_refresh=[],native_archive_max_candidate_logp_error=0.,max_candidate_logp_delta=0.,
        gold_nll_delta=0.,native_choice=0,hf_choice=0)
    bridge=dict(checks=[dict(comparisons=[dict(m)])]);plan=dict(atol=1e-4)
    assert aggregate([row],bridge,plan)['numerical_parity_and_replay_passed']
    row['generation_comparisons'][0]['argmax_match']=False
    assert not aggregate([row],bridge,plan)['numerical_parity_and_replay_passed']
    row['gold_nll_delta']=float('nan')
    with pytest.raises(ValueError):aggregate([row],bridge,plan)
