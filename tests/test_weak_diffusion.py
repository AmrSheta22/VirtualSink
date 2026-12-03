import sys
import copy
from pathlib import Path

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from weak_diffusion_probe import build_probe,materialize,validate_probe
from run_diffusion_warmstart import mix_for,configure_case_diffusion
from virtualsink.uptraining.native import set_diffusion
from virtualsink.uptraining.native import NativeLM,set_window
from virtualsink.uptraining.diffusion_diagnostics import transport_statistics
from virtualsink.uptraining.qwen import sink_attention
from test_value_diffusion import inputs,dense_reference
from test_diffusion_frozen_prefix import model
from virtualsink.uptraining.frozen_window_sinks import capture_prefix
from virtualsink.uptraining.frozen_prefix import install_frozen_prefix,frozen_scores


@pytest.mark.parametrize('eta',[.05,.1,.25])
def test_effective_two_hop_weight_and_gradients(eta):
    args=inputs();q,k,v,w,b,sv=args
    out,g=sink_attention(q,k,v,w,b,2,False,3,sv,2,1-eta,'anchored_ppr')
    base,bg=dense_reference(args,3,1,.1,'anchored_ppr')
    two,tg=dense_reference(args,3,2,0.,'anchored_ppr')
    expected=(1-eta)*base+eta*two
    torch.testing.assert_close(out,expected,atol=1e-12,rtol=1e-12)
    ga=torch.autograd.grad(out.square().sum()+g.sum(),args,retain_graph=True)
    ge=torch.autograd.grad(expected.square().sum()+bg.sum(),args)
    for a,e in zip(ga,ge):torch.testing.assert_close(a,e,atol=1e-11,rtol=1e-10)


def test_alpha_and_layer_selection_preserve_parameters():
    config=vars(model().config).copy();config['num_hidden_layers']=8
    m=NativeLM(config);set_window(m,11);names=list(m.state_dict())
    configure_case_diffusion(m,dict(method='weak_every4',hops=2,alpha=.9,diffusion_layers=[3,7]))
    assert [l.self_attn.diffusion_steps for l in m.model.layers]==[1,1,1,2,1,1,1,2]
    assert all(l.self_attn.diffusion_alpha==.9 for l in m.model.layers)
    assert list(m.state_dict())==names
    assert mix_for({'method':'weak_every4'},512)==1


def test_remote_mass_and_geometry_against_manual_causal_chain():
    # Every row selects its predecessor. Two hops move exactly two positions.
    p=torch.zeros(1,1,7,7,dtype=torch.float64)
    for i in range(7):p[0,0,i,max(0,i-1)]=1
    v=torch.arange(7,dtype=torch.float64).view(1,1,7,1)
    result=transport_statistics(p,v,2)
    assert result['remote_mass_by_head']==[1.]
    identity=torch.eye(7,dtype=torch.float64)[None,None]
    same=transport_statistics(identity,v,2)
    assert same['remote_mass_by_head']==[0.]
    assert same['rms_ratio_by_head']==[1.]
    assert same['centered_variance_ratio_by_head']==[1.]


def test_sink_coordinates_independent_of_physical_width_when_pinned():
    narrow=model();pairs=capture_prefix(narrow,torch.tensor([2,3,5,7]));wide=copy.deepcopy(narrow)
    install_frozen_prefix(narrow,pairs,11,position_capacity=11)
    install_frozen_prefix(wide,pairs,19,position_capacity=11)
    raw=torch.randn(1,4,37,4)
    for n,w in zip(narrow.model.layers,wide.model.layers):
        ns,nv=frozen_scores(n.self_attn,raw);ws,wv=frozen_scores(w.self_attn,raw)
        assert torch.equal(ns,ws) and torch.equal(nv,wv)
        assert n.self_attn.window_size!=w.self_attn.window_size


def test_counterfactual_probe_without_real_tokenizer():
    vocabulary={};next_id=[1]
    def encode(text):
        # Deterministic reversible word tokenizer, including leading-space answer tokens.
        if text.startswith(' ') and text.strip() in ['red','blue','green','yellow','black','white','orange','pink','unknown']:
            words=[text]
        else:words=text.replace('\n',' \n ').split()
        result=[]
        for word in words:
            if word not in vocabulary:vocabulary[word]=next_id[0];next_id[0]+=1
            result.append(vocabulary[word])
        return result
    data=build_probe(encode);assert validate_probe(data)
    for group in data['groups']:
        assert len(materialize(data,group,3,'near'))==512
