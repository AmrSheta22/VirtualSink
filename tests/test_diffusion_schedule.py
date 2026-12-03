"""Warm-start endpoint and gradient checks, including checkpoint recomputation."""
import copy

import pytest
import torch

from virtualsink.uptraining.native import set_diffusion, set_diffusion_mix
from virtualsink.uptraining.value_diffusion import scheduled_mix
from virtualsink.uptraining.qwen import sink_attention, parameter_groups
from virtualsink.uptraining.frozen_prefix import install_frozen_prefix, prefix_digest
from virtualsink.uptraining.frozen_window_sinks import capture_prefix
from test_diffusion_frozen_prefix import model
from test_value_diffusion import inputs, dense_reference


@pytest.mark.parametrize("checkpointed",[False,True])
def test_zero_mix_is_bitwise_baseline_with_equal_gradients(checkpointed):
    m=model();pairs=capture_prefix(m,torch.tensor([2,3,5,7]))
    install_frozen_prefix(m,pairs,11);reference=copy.deepcopy(m)
    set_diffusion(m,2,.1,mix=0)
    parameter_groups(m);parameter_groups(reference)
    if checkpointed:m.gradient_checkpointing_enable();reference.gradient_checkpointing_enable()
    m.train();reference.train();ids=torch.arange(19)[None]%31
    a=m.model(ids).last_hidden_state;b=reference.model(ids).last_hidden_state
    assert torch.equal(a,b)
    a.square().sum().backward();b.square().sum().backward()
    for (n,p),(rn,rp) in zip(m.named_parameters(),reference.named_parameters()):
        assert n==rn
        if p.requires_grad:assert torch.equal(p.grad,rp.grad),n
    assert prefix_digest(m)==prefix_digest(reference)


@pytest.mark.parametrize("mix",[.125,.5,1.])
def test_mixed_output_and_gradients_equal_dense_readout(mix):
    args=inputs();q,k,v,w,b,sv=args
    actual,g=sink_attention(q,k,v,w,b,2,False,3,sv,2,.1,"anchored_ppr",diffusion_mix=mix)
    base,gb=dense_reference(args,3,1,.1,"anchored_ppr")
    deep,gd=dense_reference(args,3,2,.1,"anchored_ppr")
    ref=(1-mix)*base+mix*deep
    torch.testing.assert_close(actual,ref,atol=1e-12,rtol=1e-12)
    ga=torch.autograd.grad(actual.square().sum()+g.sum(),args,retain_graph=True)
    ge=torch.autograd.grad(ref.square().sum()+gb.sum(),args)
    for a,e in zip(ga,ge):torch.testing.assert_close(a,e,atol=1e-11,rtol=1e-10)


def test_schedule_boundaries_and_no_parameters():
    assert [scheduled_mix(n) for n in [0,1,64,127,128,512]]==[0,1/128,.5,127/128,1,1]
    m=model();names=list(m.state_dict())
    set_diffusion(m,2,.1,mix=0);set_diffusion_mix(m,.5);set_diffusion_mix(m,1)
    assert names==list(m.state_dict())


@pytest.mark.parametrize("mix",[-.1,1.1,float("nan"),True])
def test_invalid_mix(mix):
    with pytest.raises(ValueError):set_diffusion_mix(model(),mix)
