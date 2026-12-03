"""Frozen KV remains immutable and agrees with the previous streaming decoder."""
import pytest
import torch

from virtualsink.uptraining.native import NativeLM, set_window, set_diffusion
from virtualsink.uptraining.qwen import disable_sinks, parameter_groups
from virtualsink.uptraining.frozen_window_sinks import capture_prefix, FrozenSinkDecoder
from virtualsink.uptraining.frozen_prefix import install_frozen_prefix, prefix_digest


def model():
    torch.manual_seed(51)
    m = NativeLM(dict(model_type="qwen2",hidden_size=16,intermediate_size=32,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
        hidden_act="silu",vocab_size=31,rms_norm_eps=1e-5,rope_theta=10000.,
        tie_word_embeddings=True),chunk_size=3).eval()
    set_window(m,11);disable_sinks(m)
    return m


@pytest.mark.parametrize("zero",[False,True])
def test_one_hop_matches_existing_frozen_decoder_through_eviction(zero):
    m=model();pairs=capture_prefix(m,torch.tensor([2,3,5,7]))
    ids=torch.randint(0,31,(37,))
    oracle=FrozenSinkDecoder(m,pairs,zero_values=zero)
    expected=torch.cat([oracle.hidden(ids[i:i+3]) for i in range(0,len(ids),3)])
    parameters={n:p.detach().clone() for n,p in m.named_parameters()}
    install_frozen_prefix(m,pairs,11,zero_values=zero)
    actual=m.model(ids[None]).last_hidden_state[0]
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=2e-5)
    assert parameters.keys()==dict(m.named_parameters()).keys()
    for name,p in m.named_parameters():assert torch.equal(p,parameters[name])
    assert all(l.self_attn.window_size+4==11 for l in m.model.layers)


@pytest.mark.parametrize("mode",["anchored_ppr","uniform","original_ppr"])
def test_optimization_preserves_frozen_buffers_and_gradient_paths(mode):
    m=model();pairs=capture_prefix(m,torch.tensor([2,3,5,7]))
    install_frozen_prefix(m,pairs,11);before=prefix_digest(m)
    set_diffusion(m,3,.1,mode)
    groups=parameter_groups(m,"attention")
    assert not groups[1]["params"]
    opt=torch.optim.AdamW(groups)
    m.gradient_checkpointing_enable();m.train()
    ids=torch.randint(0,31,(1,19))
    m.model(ids).last_hidden_state.square().mean().backward()
    for layer in m.model.layers:
        a=layer.self_attn
        for p in (a.q_proj.weight,a.k_proj.weight,a.v_proj.weight,a.o_proj.weight):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
        assert a.sink_w.grad is None and not a.sink_w.requires_grad
        assert not a.frozen_sink_keys.requires_grad and a.frozen_sink_keys.grad is None
    opt.step()
    assert prefix_digest(m)==before
    m.eval();modified=ids.clone();modified[:,12:]=(modified[:,12:]+1)%31
    torch.testing.assert_close(m.model(ids).last_hidden_state[:,:12],
                               m.model(modified).last_hidden_state[:,:12])


@pytest.mark.parametrize("mode",["anchored_ppr","uniform","original_ppr"])
def test_frozen_logits_dense_values_and_gradients(mode):
    from virtualsink.uptraining.qwen import sink_attention
    torch.manual_seed(4)
    q,k,v=[torch.randn(1,2,9,4,dtype=torch.float64,requires_grad=True) for _ in range(3)]
    logits=torch.randn(1,2,9,4,dtype=torch.float64,requires_grad=True)
    values=torch.randn(2,4,4,dtype=torch.float64)
    w=torch.zeros(2,4,dtype=torch.float64);b=torch.zeros(2,dtype=torch.float64)
    out,gate=sink_attention(q,k,v,w,b,2,False,3,values,3,.1,mode,logits)
    pos=torch.arange(9);mask=(pos[None,:]<=pos[:,None])&(pos[None,:]>pos[:,None]-3)
    scores=(q@k.transpose(-1,-2)/2).masked_fill(~mask,-torch.inf)
    joint=torch.cat((scores,logits),-1).softmax(-1);a=joint[...,:9];s=joint[...,9:]@values
    p=scores.softmax(-1);g=a.sum(-1);h=v if mode=="original_ppr" else p@v
    anchor=h;total=h
    for _ in range(3 if mode=="original_ppr" else 2):
        h=.9*(a@h+s)+.1*v if mode=="original_ppr" else p@h
        if mode=="anchored_ppr":h=.9*h+.1*anchor
        total=total+h
    ref=h if mode=="original_ppr" else g[...,None]*(total/3 if mode=="uniform" else h)+s
    torch.testing.assert_close(out,ref,atol=1e-12,rtol=1e-12)
    actual=torch.autograd.grad(out.square().sum()+gate.sum(),(q,k,v,logits),retain_graph=True)
    expected=torch.autograd.grad(ref.square().sum()+g.sum(),(q,k,v,logits))
    for x,y in zip(actual,expected):torch.testing.assert_close(x,y,atol=1e-11,rtol=1e-10)
