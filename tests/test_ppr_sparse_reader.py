from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
isolated=ROOT/'artifacts/ppr-hf451-libs'
if isolated.exists():sys.path.insert(0,str(isolated))
sys.path.insert(0,str(ROOT/'hpc'))

import pytest
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from ppr_hf_reference import HFDecoder
from ppr_sparse_reader import ReaderState,direct_blocks,gathered_attention,install_reader


def tiny():
    torch.manual_seed(41)
    cfg=Qwen2Config(vocab_size=48,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
        num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=128,rope_theta=10000.,
        use_sliding_window=False,sliding_window=None,attention_dropout=0.)
    cfg._attn_implementation='sdpa'
    return Qwen2ForCausalLM(cfg).float().eval().requires_grad_(False)


@pytest.mark.parametrize('remote_enabled',(False,True))
def test_gathered_swa_matches_independent_dense_mask(remote_enabled):
    torch.manual_seed(12);q=torch.randn(1,2,3,4);k=torch.randn(1,2,24,4);v=torch.randn_like(k)
    pos=torch.tensor([20,21,22]);sink=torch.randn(1,2,3,4);sv=torch.randn(1,2,4,4)
    remote=torch.tensor([0,2]).expand(1,2,3,2) if remote_enabled else None
    actual=gathered_attention(q,k,v,sink,sv,pos,window=8,remote=remote,block=4,query_chunk=2)
    keypos=torch.arange(24);mask=(keypos[None,:]<=pos[:,None])&(keypos[None,:]>pos[:,None]-8)
    if remote_enabled:mask|=((keypos//4==0)|(keypos//4==2))[None,:]
    logits=(q@k.transpose(-1,-2)/2).masked_fill(~mask,-torch.inf)
    weights=torch.cat((sink,logits),-1).softmax(-1)
    expected=weights[...,:4]@sv+weights[...,4:]@v
    torch.testing.assert_close(actual,expected)
    changed=k.clone();changed[:,:,23]=1000
    torch.testing.assert_close(actual,gathered_attention(q,changed,v,sink,sv,pos,8,remote,4),atol=0,rtol=0)
    if remote_enabled:
        with pytest.raises(ValueError):gathered_attention(q,k,v,sink,sv,pos,8,torch.full_like(remote,4),4)


def test_direct_is_exact_token_max_with_per_head_scores_and_causal_candidates():
    # A query-head average would cancel. Max over independent head scores doesn't.
    q=torch.tensor([[[[1.,0.]], [[-1.,0.]]]])
    keys=torch.tensor([[[[0.,1.],[0.,1.],[0.,1.],[0.,1.],
                         [1.,0.],[0.,1.],[0.,1.],[0.,1.],
                         [-1.,0.],[0.,1.],[0.,1.],[0.,1.],
                         [900.,0.],[900.,0.],[900.,0.],[900.,0.]]]])
    selected,scores=direct_blocks(q,keys,torch.tensor([20]),window=8,block=4)
    assert selected[0,0,0].tolist()==[1,2]
    assert scores[0].shape==(1,3)  # block3 overlaps local window and is unavailable
    changed=keys.clone();changed[:,:,12:]=-1000
    other,_=direct_blocks(q,changed,torch.tensor([20]),8,4)
    assert torch.equal(other,selected)
    multi=torch.randn(1,2,24,2);queries=torch.randn(1,4,1,2)
    global_blocks,_=direct_blocks(queries,multi,torch.tensor([20]),8,4)
    assert torch.equal(global_blocks,global_blocks[:,:1].expand_as(global_blocks))
    assert global_blocks.unique().numel()==2


@pytest.mark.parametrize('arm',('local','oracle','direct'))
def test_context_is_swa_only_and_cached_query_matches_packed_suffix(arm):
    model=tiny();pairs=[(torch.randn(1,1,4,8),torch.randn(1,1,4,8)) for _ in range(2)]
    state=ReaderState(window=8,block=4,first_layer=1,question_start=24,arm=arm,evidence=(0,2),fact_tokens=(1,9))
    install_reader(model,pairs,state)
    ids=list(range(1,25));context=HFDecoder(model);context.run(ids)
    assert not state.traces and state.routing_calls==0
    assert context.cache.reader_raw_keys[0].shape[-2]==24
    base=context.fork();state.reset(arm,24,(0,2),(1,9))
    parallel=base.run([25,26,27],True)
    original_raw=context.cache.reader_raw_keys[0].clone()
    state.reset(arm,24,(0,2),(1,9));cached=context.fork()
    for token in (25,26,27):last=cached.run([token],True)
    torch.testing.assert_close(last,parallel,atol=1e-6,rtol=1e-5)
    assert context.cache.get_seq_length()==24 and torch.equal(context.cache.reader_raw_keys[0],original_raw)
    assert state.reconstruction_allclose
    for trace in state.traces:
        if arm=='local' or trace['layer']==0:assert not trace['selections']
        else:assert all(len(c)==2 for s in trace['selections'] for c in s['selected'])


def test_oracle_and_direct_get_identical_swa_context_and_local_is_not_full_attention():
    model=tiny();pairs=[(torch.randn(1,1,4,8),torch.randn(1,1,4,8)) for _ in range(2)]
    state=ReaderState(window=8,block=4,first_layer=1,question_start=24)
    install_reader(model,pairs,state);ids=list(range(1,25));caches=[]
    for arm in ('local','oracle','direct'):
        state.arm=arm;decoder=HFDecoder(model);decoder.run(ids)
        caches.append([x.clone() for x in decoder.cache.key_cache])
    for layer in range(2):
        assert torch.equal(caches[0][layer],caches[1][layer])
        assert torch.equal(caches[0][layer],caches[2][layer])
    q=torch.randn(1,2,1,8);k=torch.randn(1,2,24,8);v=torch.randn_like(k);s=torch.randn(1,2,1,4)
    sv=torch.randn(1,2,4,8);pos=torch.tensor([23])
    local=gathered_attention(q,k,v,s,sv,pos,window=8)
    changed=v.clone();changed[:,:,:16]=10000
    torch.testing.assert_close(local,gathered_attention(q,k,changed,s,sv,pos,window=8),atol=0,rtol=0)
