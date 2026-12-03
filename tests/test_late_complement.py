"""Causal bridge routing, fixed budgets, abstention and metadata separation."""
import importlib
import math
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from late_complement_router import complementary_routes,make_controller,pool_queries
from late_complement_data import build_fresh,SEED_TRIPLES
from virtualsink.attention.temporal_ppr import RouterConfig,route


def test_first_tile_matches_semantic_and_causal_budget():
    torch.manual_seed(12);q=torch.randn(1,2,25,6);k=torch.randn_like(q);b=torch.randn_like(q)
    cfg=RouterConfig(gate='none',method='semantic')
    expected=route(q,k,cfg)[0]
    for bridge,diversity in [(True,True),(True,False),(False,True)]:
        selected,bias,_=complementary_routes(q,k,b,cfg,bridge=bridge,diversity=diversity)
        assert torch.equal(selected[...,0],expected[...,0])
        assert torch.count_nonzero(bias)==0
        for i in range(25):
            for z in selected[0,:,i,:].tolist():
                valid=[j for j in z if j>=0]
                assert len(valid)==len(set(valid))==min(2,max(0,i-4))
                assert all(j<i-4 for j in valid)


def test_future_and_in_window_features_cannot_affect_current_route():
    torch.manual_seed(2);q=torch.randn(1,1,24,5);k=torch.randn_like(q);b=torch.randn_like(q)
    cfg=RouterConfig(gate='none');old=complementary_routes(q,k,b,cfg)[0]
    changed_k=k.clone();changed_b=b.clone()
    # Row 15 may only read completed blocks 0..10.
    changed_k[...,11:,:]=1e8;changed_b[...,11:,:]=-1e8
    changed=complementary_routes(q,changed_k,changed_b,cfg)[0]
    assert torch.equal(old[...,:16,:],changed[...,:16,:])


def test_bridge_retrieves_complement_and_diversity_ablation():
    q=torch.zeros(1,1,12,3);k=torch.zeros_like(q);b=torch.zeros_like(q)
    q[...,11,:]=torch.tensor([1.,0.,0.])
    k[...,0,:]=torch.tensor([10.,0.,0.]);k[...,1,:]=torch.tensor([9.,0.,0.]);k[...,2,:]=torch.tensor([0.,10.,0.])
    b[...,0,:]=torch.tensor([0.,1.,0.])
    cfg=RouterConfig(gate='none')
    chosen=complementary_routes(q,k,b,cfg,bridge=True,diversity=True)[0]
    assert chosen[0,0,11,:].tolist()==[0,2]
    without=complementary_routes(q,k,b,cfg,bridge=False,diversity=False)[0]
    assert without[0,0,11,:].tolist()==[0,1]


def test_partial_block_pool_uses_actual_counts():
    q=torch.arange(70,dtype=torch.float32).reshape(1,1,35,2)
    pooled=pool_queries(q,32)
    assert torch.equal(pooled[...,0,:],q[...,:32,:].mean(-2))
    assert torch.equal(pooled[...,1,:],q[...,32:,:].mean(-2))


def test_autonomous_routes_ignore_fact_metadata():
    torch.manual_seed(5);q=torch.randn(1,2,24,5);k=torch.randn_like(q);b=torch.randn_like(q)
    cfg=RouterConfig(gate='none',method='semantic')
    graph=SimpleNamespace(route=route)
    outcomes=[]
    for blocks in ([1,2],[3,4]):
        controller=make_controller('complement_late',graph)
        controller.begin(dict(query_block=23,evidence=[dict(block=z) for z in blocks]))
        for l in range(17):
            controller.set_queries(l,b)
            out=controller(q,k,cfg)
            if l<16:assert torch.equal(out[0],route(q,k,cfg)[0])
        outcomes.append(out[0])
    assert torch.equal(*outcomes)


def test_fresh_generator_disjoint_balanced_counterfactuals():
    import ppr_distance_benchmark as benchmark
    vocabulary={}
    def encode(text):
        tokens=re.findall(r'\w+|[^\w\s]',text)
        return [vocabulary.setdefault(t,len(vocabulary)+1) for t in tokens]
    original=benchmark.SEEDS;parent=benchmark.build_dataset(encode)
    fresh=build_fresh(encode,benchmark,parent)
    assert benchmark.SEEDS==original and len(fresh['groups'])==12
    assert len(set(fresh['generation_seeds']))==12
    for g in fresh['groups']:
        zero=benchmark.materialize(g,0)
        for truth in range(1,8):
            other=benchmark.materialize(g,truth)
            assert [i for i,(a,b) in enumerate(zip(zero,other)) if a!=b]==[g['label_position']]
    with pytest.raises(ValueError):build_fresh(encode,benchmark,fresh)
