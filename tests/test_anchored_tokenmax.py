"""One-constraint ablation: unchanged score population, fixed first candidate."""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
import tokenmax_pair_router as original
from anchored_tokenmax_router import anchored_rank_pair,isolated_implementation,make_controller
from late_complement_router import standardize
from virtualsink.attention.temporal_ppr import RouterConfig,route


def test_same_objective_with_only_argmax_restricted():
    torch.manual_seed(91)
    ids=torch.tensor([[[12,4,8,1],[7,3,5,-1]]]);relevance=torch.randn(1,2,4)
    links=torch.randn(1,2,4,4)
    chosen=anchored_rank_pair(ids,relevance,links)
    valid=ids>=0;backward=valid[..., :,None]&valid[...,None,:]&(ids[..., :,None]>ids[...,None,:])
    rz=standardize(relevance,valid)
    lz=standardize(links.flatten(-2),backward.flatten(-2)).reshape_as(links)
    for head in range(2):
        possibilities=[]
        for other in range(1,4):
            if ids[0,head,other]<0:continue
            a,b=(0,other) if ids[0,head,0]>ids[0,head,other] else (other,0)
            possibilities.append((float(rz[0,head,a]+rz[0,head,b]+lz[0,head,a,b]),other))
        best=max(possibilities)[1]
        assert chosen[0,head].tolist()==[ids[0,head,0],ids[0,head,best]]


def test_constraint_is_inert_when_unrestricted_optimum_keeps_anchor():
    torch.manual_seed(92);ids=torch.arange(16)[None,None].expand(2,3,-1)
    values=torch.randn(2,3,16);values[...,0]+=5
    links=torch.randn(2,3,16,16)
    free=original.rank_pair(ids,values,links);fixed=anchored_rank_pair(ids,values,links)
    retained=(free==ids[...,:1]).any(-1)
    assert retained.any() and torch.equal(free[retained],fixed[retained])
    assert torch.equal(fixed[...,0],ids[...,0])


def test_padding_and_one_candidate_fallback():
    ids=torch.tensor([[[2,-1,-1],[-1,-1,-1]]]);values=torch.tensor([[[1.,-torch.inf,-torch.inf],[-torch.inf,-torch.inf,-torch.inf]]])
    links=torch.full((1,2,3,3),1e20)
    assert anchored_rank_pair(ids,values,links).tolist()==[[[2,-1],[-1,-1]]]
    assert anchored_rank_pair(ids[...,:1],values[...,:1],links[...,:1,:1]).shape[-1]==1


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_all_rows_preserve_direct_first_and_candidate_generation(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    torch.manual_seed(93);q=torch.randn(1,2,22,6,device=device);keys=torch.randn(1,2,673,6,device=device)
    pooled=torch.randn_like(q);cfg=RouterConfig(gate='none');clone=isolated_implementation(original)
    for cosine in [False,True]:
        direct=original.tokenmax_routes(q,keys,pooled,cfg,cosine=cosine)
        fixed=clone.tokenmax_routes(q,keys,pooled,cfg,cosine=cosine,pair=True)
        assert torch.equal(direct[2]['candidates'],fixed[2]['candidates'])
        assert torch.equal(direct[0][...,0],fixed[0][...,0])
        for row in range(22):
            for head in range(2):
                z=[i for i in fixed[0][0,head,row].tolist() if i>=0]
                pool=fixed[2]['candidates'][0,head,row].tolist()
                assert len(z)==len(set(z))==min(2,max(0,row-4))
                assert set(z)<=set(pool) and all(i<row-4 for i in z)


def test_private_clone_does_not_mutate_parent_or_use_fact_locations():
    saved=original.rank_pair;torch.manual_seed(94)
    q=torch.randn(1,2,22,6);keys=torch.randn(1,2,673,6);pooled=torch.randn_like(q)
    cfg=RouterConfig(gate='none');outputs=[]
    for facts in [[1,2],[3,4]]:
        controller=make_controller('anchor_raw_late',SimpleNamespace(route=route),original)
        controller.begin(dict(query_block=21,evidence=[dict(block=j) for j in facts]))
        for layer in range(17):
            controller.set_queries(layer,pooled);controller.set_keys(layer,keys)
            out=controller(q,pooled,cfg)
        outputs.append(out[0]);assert original.rank_pair is saved
        assert all(controller.records[-1]['rank1_retained_by_kv_group'])
    assert torch.equal(*outputs)


def test_backgrounds_are_fresh_and_counterfactuals_change_one_token():
    import re
    import ppr_distance_benchmark as benchmark
    import late_complement_data as builder
    import tokenmax_pair_data as old_pair
    from anchored_tokenmax_data import build_dataset
    vocabulary={}
    def encode(text):return [vocabulary.setdefault(t,len(vocabulary)+1) for t in re.findall(r'\w+|[^\w\s]',text)]
    first=benchmark.build_dataset(encode);second=builder.build_fresh(encode,benchmark,first)
    previous=dict(groups=first['groups']+second['groups'])
    third=old_pair.build_dataset(encode,benchmark,builder,previous)
    previous['groups']+=third['groups'];fresh=build_dataset(encode,benchmark,builder,previous)
    assert len(fresh['groups'])==12
    assert not set(fresh['generation_seeds'])&{g['data_seed'] for g in previous['groups']}
    for g in fresh['groups']:
        zero=benchmark.materialize(g,0)
        for label in range(1,8):
            variant=benchmark.materialize(g,label)
            assert [i for i,(a,b) in enumerate(zip(zero,variant)) if a!=b]==[g['label_position']]
