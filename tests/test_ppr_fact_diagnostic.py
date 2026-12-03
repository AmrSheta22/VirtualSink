"""Protect joint-coverage semantics, causal budgets and layer-local swaps."""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from ppr_fact_diagnostic import coverage,make_hook,swapped_selection,targets

EVIDENCE=[dict(kind='relation',block=8),dict(kind='value',block=2)]


def test_cross_head_union_is_not_joint_group_access():
    c=coverage(dict(selected_by_kv_group=[[8,3],[2,4]]),EVIDENCE)
    assert c['union_both'] and c['both_fraction']==0
    assert c['relation_fraction']==c['value_fraction']==.5
    assert coverage(dict(selected_by_kv_group=[[8,2],[3,4]]),EVIDENCE)['both_fraction']==.5


def test_stage_partitions_and_single_fact_targets():
    for layer in range(24):
        active=[arm for arm in ('both_early','both_middle','both_late') if targets(arm,layer)]
        assert len(active)==1
        assert targets('relation_all',layer)==('relation',)
        assert targets('value_all',layer)==('value',)
        assert targets('baseline',layer)==()
    assert [l for l in range(24) if targets('both_middle',l)]==list(range(8,16))
    with pytest.raises(ValueError):targets('both_all',24)


def test_swap_preserves_spare_and_removes_duplicates():
    assert swapped_selection([8,7],[8],20,4)==[8,7]
    assert swapped_selection([7,8],[8],20,4)==[8,7]
    assert swapped_selection([7,6],[8,2],20,4)==[8,2]
    assert swapped_selection([-1,-1],[8],20,4)==[8,15]
    with pytest.raises(ValueError):swapped_selection([2,3],[16],20,4)
    with pytest.raises(ValueError):swapped_selection([2,3],[8,8],20,4)


def test_intervention_only_changes_query_and_active_layers():
    original=torch.full((1,2,21,2),-1,dtype=torch.long)
    original[:,:,20,:]=torch.tensor([7,6])
    def route(q,k,cfg):return original,torch.zeros_like(original,dtype=torch.float32),{}
    hook=make_hook('semantic','both_late',SimpleNamespace(route=route))
    hook.begin(dict(query_block=20,evidence=EVIDENCE))
    cfg=SimpleNamespace(window=128,block_size=32)
    # dataclasses.replace is used by the original semantic wrapper.
    from dataclasses import dataclass
    @dataclass
    class Config:
        window:int=128
        block_size:int=32
        method:str='semantic'
        gate:str='none'
    q=torch.randn(1,2,21,4)
    for layer in range(24):
        selected,_,_=hook(q,q,Config())
        assert torch.equal(selected[:,:,:20],original[:,:,:20])
        if layer<16:assert torch.equal(selected,original)
        else:
            assert selected[0,:,20,:].tolist()==[[8,2],[8,2]]
            assert hook.records[-1]['mean_group_recall']==1
    assert original[0,:,20,:].tolist()==[[7,6],[7,6]]


def test_baseline_is_exact_object_identity():
    chosen=torch.full((1,2,21,2),-1,dtype=torch.long)
    bias=torch.zeros_like(chosen,dtype=torch.float32)
    from dataclasses import dataclass
    @dataclass
    class Config:
        window:int=128
        block_size:int=32
        method:str='semantic'
        gate:str='none'
    hook=make_hook('semantic','baseline',SimpleNamespace(route=lambda *args:(chosen,bias,{})))
    hook.begin(dict(query_block=20,evidence=EVIDENCE))
    result=hook(torch.zeros(1,2,21,4),None,Config())
    assert result[0] is chosen and result[1] is bias
