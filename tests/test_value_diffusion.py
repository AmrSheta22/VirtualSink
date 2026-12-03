"""Independent dense oracles for the fixed-graph, banded implementation."""
import pytest
import torch

from virtualsink.uptraining.qwen import sink_attention, parameter_groups
from virtualsink.uptraining.native import NativeLM, set_window, set_diffusion


def inputs(device="cpu", dtype=torch.float64, sinks=2):
    torch.manual_seed(42)
    shapes = [(1, 2, 9, 4)] * 3 + [(2, sinks, 4), (2, sinks), (2, sinks, 4)]
    return [torch.randn(*s, device=device, dtype=dtype, requires_grad=True) for s in shapes]


def dense_reference(args, window, steps, alpha, mode):
    q, k, v, w, b, sv = args
    n = q.shape[-2]
    pos = torch.arange(n, device=q.device)
    allowed = (pos[None, :] <= pos[:, None]) & (pos[None, :] > pos[:, None] - window)
    score = (q @ k.transpose(-1, -2) / 2).masked_fill(~allowed, -torch.inf)
    sink = q @ w.transpose(-1, -2) + b[None, :, None]
    weights = torch.cat((score, sink), -1).softmax(-1)
    physical, virtual = weights[..., :n], weights[..., n:]
    gate = physical.sum(-1)
    source = virtual @ sv
    p = score.softmax(-1)
    if mode == "original_ppr":
        states = v
        for _ in range(steps):
            states = (1-alpha) * (physical @ states + source) + alpha*v
        return states, gate
    anchor = p @ v
    states = anchor
    total = states
    for _ in range(1, steps):
        states = p @ states
        if mode == "anchored_ppr":
            states = (1-alpha)*states + alpha*anchor
        total = total + states
    return gate[..., None]*(total/steps if mode == "uniform" else states)+source, gate


@pytest.mark.parametrize("mode", ["anchored_ppr", "uniform", "original_ppr"])
@pytest.mark.parametrize("steps,window,alpha,chunk", [(1,3,.1,2), (2,3,.1,2), (4,3,.1,4),
    (3,1,0.,2), (3,20,1.,4), (3,4,0.,1)])
def test_dense_values_and_all_gradients(mode, steps, window, alpha, chunk):
    args = inputs()
    q,k,v,w,b,sv = args
    actual, gate = sink_attention(q,k,v,w,b,chunk,False,window,sv,steps,alpha,mode)
    expected, expected_gate = dense_reference(args, window, steps, alpha, mode)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(gate, expected_gate, atol=1e-12, rtol=1e-12)
    ga = torch.autograd.grad(actual.square().sum()+gate.sum(), args, retain_graph=True)
    ge = torch.autograd.grad(expected.square().sum()+expected_gate.sum(), args)
    for a,e in zip(ga,ge):
        torch.testing.assert_close(a,e,atol=1e-11,rtol=1e-10)


@pytest.mark.parametrize("mode", ["anchored_ppr", "uniform", "original_ppr"])
def test_exact_causal_receptive_field_and_prefix_consistency(mode):
    # Positive uniform weights avoid cancellation concealing reachable paths.
    q,k,v,w,b,sv=inputs()
    q=q.detach().zero_(); k=k.detach().zero_()
    w=w.detach().zero_(); b=b.detach().fill_(-2); sv=sv.detach().zero_()
    out,_=sink_attention(q,k,v,w,b,2,False,3,sv,3,.1,mode)
    grad=torch.autograd.grad(out[:,:,7].sum(),v)[0]
    assert grad[:,:,:1].count_nonzero()==0  # earliest reachable token: 7-3*(3-1)=1
    assert grad[:,:,8:].count_nonzero()==0
    assert (grad[:,:,1:8]>0).all()
    # Recomputing a causal prefix must reproduce all its full-block outputs.
    short,_=sink_attention(q[:,:,:6],k[:,:,:6],v[:,:,:6],w,b,4,False,3,sv,3,.1,mode)
    torch.testing.assert_close(short,out[:,:,:6],atol=1e-12,rtol=1e-12)


def tiny_model():
    return NativeLM(dict(model_type="qwen2",vocab_size=31,hidden_size=16,intermediate_size=32,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,hidden_act="silu",
        rope_theta=10000.,rms_norm_eps=1e-6,tie_word_embeddings=True),chunk_size=2)


@pytest.mark.parametrize("mode", ["anchored_ppr", "uniform"])
def test_one_hop_bitwise_compatibility_and_no_new_parameters(mode):
    model=tiny_model().eval();set_window(model,3)
    state={n:p.clone() for n,p in model.state_dict().items()}
    tokens=torch.arange(8)[None]
    ref=model.model(tokens).last_hidden_state
    set_diffusion(model,1,.2,mode)
    assert torch.equal(ref,model.model(tokens).last_hidden_state)
    set_diffusion(model,4,.2,mode)
    assert state.keys()==model.state_dict().keys()
    for n,p in model.state_dict().items(): assert torch.equal(state[n],p)
    parameter_groups(model,"attention")
    model.gradient_checkpointing_enable();model.train()
    model.model(tokens).last_hidden_state.square().sum().backward()
    for n,p in model.named_parameters():
        if p.requires_grad: assert p.grad is not None and torch.isfinite(p.grad).all(),n


def test_sink_gate_applied_once_and_nonzero_source_preserved():
    q,k,v,w,b,sv=inputs(sinks=1)
    q=q.detach().zero_();k=k.detach().zero_();w=w.detach().zero_();b=b.detach().fill_(1e4)
    sv=sv.detach().fill_(2)
    out,gate=sink_attention(q,k,v,w,b,2,False,3,sv,4,.1,"anchored_ppr")
    assert torch.isfinite(out).all() and gate.count_nonzero()==0
    torch.testing.assert_close(out,torch.full_like(out,2),atol=0,rtol=0)


@pytest.mark.parametrize("steps,alpha,mode", [(0,.1,"uniform"),(True,.1,"uniform"),
    (2,-.1,"uniform"),(2,float("nan"),"uniform"),(2,.1,"unknown")])
def test_invalid_configuration(steps,alpha,mode):
    with pytest.raises(ValueError): set_diffusion(tiny_model(),steps,alpha,mode)


def test_requires_local_window():
    with pytest.raises(ValueError):set_diffusion(tiny_model(),2)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA GPU required")
@pytest.mark.parametrize("mode", ["anchored_ppr","uniform","original_ppr"])
def test_cuda_dense_reference(mode):
    args=inputs("cuda",torch.float32)
    q,k,v,w,b,sv=args
    out,gate=sink_attention(q,k,v,w,b,2,False,3,sv,4,.1,mode)
    ref,rg=dense_reference(args,3,4,.1,mode)
    torch.testing.assert_close(out,ref,atol=2e-6,rtol=2e-5)
    torch.testing.assert_close(gate,rg,atol=2e-6,rtol=2e-5)
    actual=torch.autograd.grad(out.square().sum()+gate.sum(),args,retain_graph=True)
    expected=torch.autograd.grad(ref.square().sum()+rg.sum(),args)
    for a,e in zip(actual,expected):torch.testing.assert_close(a,e,atol=1e-5,rtol=1e-4)
