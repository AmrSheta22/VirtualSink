"""Causal candidate generation, pair objective, metadata separation and padding."""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from tokenmax_pair_router import tokenmax_routes,rank_pair,make_controller
from virtualsink.attention.temporal_ppr import RouterConfig,route


def features(device='cpu'):
    torch.manual_seed(61);tokens=torch.randn(1,2,673,6,device=device)
    pooled=torch.randn(1,2,22,6,device=device);q=torch.randn_like(pooled)
    return q,tokens,pooled


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('pair',[False,True])
def test_causal_distinct_candidate_budget(device,pair):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    q,t,p=features(device);cfg=RouterConfig(gate='none')
    for cosine in [False,True]:
        chosen,bias,stats=tokenmax_routes(q,t,p,cfg,cosine=cosine,pair=pair)
        assert torch.count_nonzero(bias)==0
        for row in range(22):
            for head in range(2):
                selected=[j for j in chosen[0,head,row].tolist() if j>=0]
                pool=[j for j in stats['candidates'][0,head,row].tolist() if j>=0]
                assert len(selected)==len(set(selected))==min(2,max(0,row-4))
                assert len(pool)==len(set(pool))==min(16,max(0,row-4))
                assert set(selected)<=set(pool) and all(j<row-4 for j in pool)


def test_causal_link_pair_can_replace_direct_second_candidate():
    ids=torch.tensor([[[9,8,3]]]);scores=torch.tensor([[[3.,2.,1.9]]])
    links=torch.zeros(1,1,3,3);links[...,0,2]=20.
    assert rank_pair(ids,scores,links).tolist()==[[[9,3]]]
    assert rank_pair(ids,scores,links,link_weight=0).tolist()==[[[9,8]]]
    links[...,2,0]=1e8  # Forward-in-time link cannot affect the selected pair.
    assert rank_pair(ids,scores,links).tolist()==[[[9,3]]]


def test_invalid_padded_candidates_do_not_affect_pair_statistics():
    ids=torch.tensor([[[7,3,-1]]]);values=torch.tensor([[[1.,0.,-torch.inf]]])
    links=torch.tensor([[[[0.,.2,1e20],[1e20,0.,1e20],[1e20,1e20,1e20]]]])
    assert rank_pair(ids,values,links).tolist()==[[[7,3]]]
    assert rank_pair(torch.tensor([[[2,-1,-1]]]),values,links).tolist()==[[[2,-1]]]


def test_future_tokens_cannot_affect_earlier_rows():
    q,t,p=features();cfg=RouterConfig(gate='none')
    for pair in [False,True]:
        old=tokenmax_routes(q,t,p,cfg,pair=pair)[0]
        keys=t.clone();queries=p.clone();keys[...,320:,:]=1e8;queries[...,10:,:]=-1e8
        new=tokenmax_routes(q,keys,queries,cfg,pair=pair)[0]
        assert torch.equal(old[...,:15,:],new[...,:15,:])


def test_all_negative_token_scores_do_not_select_padding():
    q=torch.ones(1,1,4,1);keys=-torch.ones(1,1,7,1);p=torch.ones_like(q)
    cfg=RouterConfig(block_size=2,window=2,gate='none')
    selected,_,_=tokenmax_routes(q,keys,p,cfg,pair=True)
    assert all(j in [0,1] for j in selected[0,0,3].tolist())


def test_autonomous_controller_ignores_fact_locations():
    q,t,p=features();cfg=RouterConfig(gate='none',method='semantic');outputs=[]
    for blocks in [[1,2],[3,4]]:
        control=make_controller('pair_raw_late',SimpleNamespace(route=route))
        control.begin(dict(query_block=21,evidence=[dict(block=j) for j in blocks]))
        for layer in range(17):
            control.set_queries(layer,p);control.set_keys(layer,t)
            out=control(q,p,cfg)
            if layer<16:assert torch.equal(out[0],route(q,p,cfg)[0])
        outputs.append(out[0])
    assert torch.equal(*outputs)


def test_new_backgrounds_exclude_both_prior_context_sets():
    import re
    import late_complement_data as builder
    import ppr_distance_benchmark as benchmark
    from tokenmax_pair_data import build_dataset
    vocabulary={}
    def encode(text):
        return [vocabulary.setdefault(t,len(vocabulary)+1) for t in re.findall(r'\w+|[^\w\s]',text)]
    original=benchmark.build_dataset(encode)
    previous=builder.build_fresh(encode,benchmark,original)
    excluded=dict(groups=original['groups']+previous['groups'])
    fresh=build_dataset(encode,benchmark,builder,excluded)
    assert len(fresh['groups'])==12 and fresh['examples']==96
    assert not set(fresh['generation_seeds'])&set(g['data_seed'] for g in excluded['groups'])
    for group in fresh['groups']:
        a=benchmark.materialize(group,0)
        for label in range(1,8):
            b=benchmark.materialize(group,label)
            assert [i for i,(x,y) in enumerate(zip(a,b)) if x!=y]==[group['label_position']]
