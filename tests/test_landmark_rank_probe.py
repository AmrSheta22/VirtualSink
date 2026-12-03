"""Validate score equivalence, max-padding, causality, tie ranks and hook parity."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from landmark_rank_probe import block_max,candidate_scores,describe_scores,make_probe,rank_bounds
from virtualsink.attention.temporal_ppr import RouterConfig,route


def features(dtype=torch.float64,device='cpu'):
    torch.manual_seed(31)
    tokens=torch.randn(1,2,321,6,dtype=dtype,device=device)
    padded=torch.nn.functional.pad(tokens,(0,0,0,31))
    means=padded.reshape(1,2,11,32,6).sum(-2)
    counts=torch.full((11,),32,device=device);counts[-1]=1
    means=means/counts[:,None]
    return torch.randn_like(means),means,tokens


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_raw_mean_equivalence_and_max_dominance(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    q,k,tokens=features(torch.float32,device);cfg=RouterConfig(method='semantic',gate='none')
    scores,_,_,eligible=candidate_scores(q,k,tokens,10,cfg)
    expected=route(q,k,cfg)[0][...,10,:]
    assert torch.equal(scores['mean_raw'].topk(2,-1).indices,expected)
    assert torch.all(scores['max_raw'][...,eligible]>=scores['mean_raw'][...,eligible]-1e-5)


def test_max_of_tokens_is_not_coordinatewise_max_key():
    q=torch.zeros(1,1,8,2);q[...,7,:]=torch.tensor([1.,-1.])
    tokens=torch.zeros(1,1,16,2);tokens[...,0,:]=torch.tensor([3.,10.]);tokens[...,1,:]=torch.tensor([1.,-2.])
    means=tokens.reshape(1,1,8,2,2).mean(-2)
    cfg=RouterConfig(block_size=2,window=2,gate='none')
    scores,pos,_,_=candidate_scores(q,means,tokens,7,cfg)
    assert scores['max_raw'][0,0,0].item()==pytest.approx(3/2**.5)
    assert pos['max_raw'][0,0,0].item()==1


def test_negative_partial_block_cannot_choose_padding():
    values,positions=block_max(torch.tensor([[[-4.,-5.,-6.]]]),2)
    assert values.tolist()==[[[-4.,-6.]]]
    assert positions.tolist()==[[[0,2]]]


def test_future_and_local_features_are_masked():
    q,k,tokens=features();cfg=RouterConfig(gate='none')
    old=candidate_scores(q,k,tokens,9,cfg)[0]
    k[...,5:,:]=1e10;tokens[...,160:,:]=-1e10
    new=candidate_scores(q,k,tokens,9,cfg)[0]
    for method in old:
        assert torch.equal(old[method],new[method])


def test_cosine_invariance_to_positive_key_rescaling():
    q,k,tokens=features();cfg=RouterConfig(gate='none')
    a=candidate_scores(q,k,tokens,10,cfg)[0]
    b=candidate_scores(q,k*7,tokens*7,10,cfg)[0]
    for name in ['mean_cosine','max_cosine']:torch.testing.assert_close(a[name],b[name])


def test_tie_intervals_and_stable_top2():
    assert rank_bounds([2.,2.,1.,-float('inf')],0)==(1,2)
    assert rank_bounds([2.,2.,1.,-float('inf')],2)==(3,3)
    with pytest.raises(ValueError):rank_bounds([1.,-float('inf')],1)


def test_read_only_route_and_rank_records():
    q,k,tokens=features();cfg=RouterConfig(method='semantic',gate='none')
    probe=make_probe(SimpleNamespace(route=route))
    probe.begin(dict(query_block=10,label_position=64,evidence=[
        dict(kind='value',block=2,start=64,end=75),dict(kind='relation',block=3,start=97,end=108)]))
    probe.set_keys(0,tokens)
    actual=probe(q,k,cfg)
    expected=route(q,k,cfg)
    assert torch.equal(actual[0],expected[0]) and torch.equal(actual[1],expected[1])
    assert len(probe.ranking)==1
    for method,heads in probe.ranking[0]['methods'].items():
        assert len(heads)==2
        for head in heads:
            assert all(j<6 for j in head['top_blocks'])
            assert head['facts']['value']['rank_min']<=head['facts']['value']['rank_max']
