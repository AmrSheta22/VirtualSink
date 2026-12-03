"""Distance arithmetic, counterfactual isolation, causal routes and graph horizons."""
from dataclasses import replace
import re
from pathlib import Path

import pytest
import torch


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'hpc'))
    import ppr_distance_benchmark as data
    import ppr_distance_router as router
    from virtualsink.attention import temporal_ppr as original
    return data,router,original


@pytest.fixture(scope='module')
def fake_encoder():
    vocabulary={}
    def encode(text):
        result=[]
        for token in re.findall(r'\w+|[^\w\s]',text):
            if token not in vocabulary:vocabulary[token]=len(vocabulary)+1
            result.append(vocabulary[token])
        return result
    return encode


def test_dataset_counterfactuals_distances_and_alignment(modules,fake_encoder):
    data,_,_=modules;dataset=data.build_dataset(fake_encoder)
    assert len(dataset['groups'])==30 and sum(g['primary'] for g in dataset['groups'])==24
    for g in dataset['groups']:
        assert (g['length']-1)%32==g['alignment']
        assert g['actual_label_distance']==g['prediction_position']-g['label_position']
        if g['primary']:assert g['query_start']<g['query_block']*32
        else:assert g['query_start']>g['query_block']*32
        if g['requested_distance']>=2048:assert g['actual_label_distance']>1024
        if g['requested_distance']==6144:assert g['actual_label_distance']>24*191
        first=data.materialize(g,0)
        for label in range(1,8):
            row=data.materialize(g,label)
            assert [i for i,(a,b) in enumerate(zip(first,row)) if a!=b]==[g['label_position']]
            assert data.materialize(g,label,'missing')==data.materialize(g,0,'missing')
        near=data.materialize(g,7,'repeat_near')
        assert len(near)==len(first) and near[g['label_position']]==g['candidates'][7]
    assert data.payload_hash(dataset)==data.payload_hash(data.build_dataset(fake_encoder))


def test_shortcuts_change_hop_bound_without_time_reversal(modules):
    _,r,_=modules
    assert r.graph_distance(200,0,dyadic=False)==50
    assert r.graph_distance(200,0,dyadic=True)==3
    assert r.graph_distance(128,0,dyadic=True)==1
    assert r.graph_distance(0,128)==float('inf')


def test_local_diffusion_cannot_reach_outside_k_window(modules):
    _,router,original=modules
    cfg=original.RouterConfig(steps=8,gate='none')
    torch.manual_seed(4);q,k=[torch.randn(1,2,80,4) for _ in range(2)]
    ids,weights=router.local_transition(q,k,cfg)
    torch.testing.assert_close(weights.sum(-1),torch.ones(1,2,80))
    pi=original.diffuse(ids,weights,torch.tensor([79]),8,.15)
    assert torch.count_nonzero(pi[...,:47])==0
    torch.testing.assert_close(pi.sum(-1),torch.ones(1,2,1))


@pytest.mark.parametrize('policy',['swa192','random','semantic','ppr_local_k8','ppr_dyadic_k1','ppr_dyadic_k8','oracle'])
def test_route_interventions_are_causal_and_budget_bounded(modules,policy):
    _,router,original=modules
    cfg=original.RouterConfig(gate='none',window=192 if policy=='swa192' else 128,
                              method='swa' if policy=='swa192' else 'ppr')
    q,k=[torch.randn(1,2,80,4) for _ in range(2)]
    hook=router.RouteIntervention(policy,original)
    group=dict(query_block=79,evidence=[dict(block=5),dict(block=20)],base_group='test')
    hook.begin(group);chosen,bias,_=hook(q,k,cfg)
    assert chosen.shape[-1]<=2 and torch.isfinite(bias).all() and bias.eq(0).all()
    assert len(hook.records)==1
    if policy=='oracle':assert hook.records[0]['mean_group_recall']==1
    if policy=='random':
        other=hook(q+3,k-2,cfg)[0]
        assert torch.equal(chosen,other)
    if policy=='semantic':
        expected=original.route(q,k,replace(cfg,method='semantic'))[0]
        assert torch.equal(chosen,expected)


def test_oracle_rejects_window_or_future_evidence(modules):
    _,router,original=modules
    hook=router.RouteIntervention('oracle',original)
    hook.begin(dict(query_block=20,evidence=[dict(block=19)],base_group='bad'))
    with pytest.raises(ValueError,match='oracle evidence'):
        hook(torch.zeros(1,2,21,4),torch.zeros(1,2,21,4),original.RouterConfig(gate='none'))
