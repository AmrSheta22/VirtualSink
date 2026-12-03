"""Matched training plans, uninspected block selection and exact replay gates."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def modules(monkeypatch):
    hpc=Path(__file__).resolve().parents[1]/'hpc'
    monkeypatch.syspath_prepend(str(hpc))
    import ungated_selector_plan as plan
    import run_ungated_selector_control as run
    return plan,run


def original_plan():
    cases=[]
    for seed in [1729,2718,3141]:
        cases.extend([dict(id=f'semantic_topk-seed{seed}',method='semantic_topk',seed=seed,
                           router=dict(method='semantic',gate='normalized',steps=8,window=128)),
                      dict(id=f'ppr_semantic_k8_ungated-seed{seed}',method='ppr_semantic_k8_ungated',seed=seed,
                           router=dict(method='ppr',gate='none',steps=8,window=128))])
    return dict(cases=cases,seeds=[1729,2718,3141],training_order={str(s):[2,7,4] for s in [1729,2718,3141]},
        seq_len=512,steps=24,accumulation=1,lr=2e-5,chunk_size=32,validation_blocks=4,test_blocks=8,
        model='pinned-model',model_revision='pinned-revision')


def test_matched_cohort_and_additional_blocks_are_reproducible(modules):
    plan,_=modules;original=original_plan();saved=copy.deepcopy(original)
    new,extra=plan.build_plan(original,dict(validation=273,test=285))
    plan.validate_matched_plan(new,original,extra)
    assert original==saved and len(new['cases'])==6
    assert (new,extra)==plan.build_plan(original,dict(validation=273,test=285))
    assert len(extra['validation'])==16 and min(extra['validation'])>=4
    assert len(extra['test'])==32 and min(extra['test'])>=8


@pytest.mark.parametrize('change',['gate','budget','order','overlap'])
def test_plan_rejects_confounds(modules,change):
    plan,_=modules;old=original_plan();new,extra=plan.build_plan(old,dict(validation=273,test=285))
    if change=='gate':new['cases'][1]['router']['gate']='normalized'
    elif change=='budget':new['steps']=25
    elif change=='order':new['training_order']['1729']=[7,2,4]
    else:extra['validation'][0]=0
    with pytest.raises(ValueError):plan.validate_matched_plan(new,old,extra)


def replay_fixture(folder):
    folder.mkdir()
    metrics=[dict(step=i+1,ce=2.+i,grad_norm=.5,lr=2e-5,seconds=1.) for i in range(2)]
    (folder/'metrics.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in metrics))
    torch.save({'attention.weight':torch.tensor([1.,2.,3.])},folder/'adapter.pt')
    score=dict(per_block_ce=[2.,3.],ce=2.5)
    return {key:copy.deepcopy(score) for key in ['initial_validation','final_validation','test']}


def test_exact_replay_ignores_wall_time_but_checks_tensors(modules,tmp_path):
    _,run=modules;old=tmp_path/'old';new=tmp_path/'new'
    previous=replay_fixture(old);actual=replay_fixture(new)
    text=(new/'metrics.jsonl').read_text().replace('"seconds": 1.0','"seconds": 9.0')
    (new/'metrics.jsonl').write_text(text)
    assert run.validate_reproduction(actual,previous,new,old)['passed']
    torch.save({'attention.weight':torch.tensor([1.,2.,3.001])},new/'adapter.pt')
    with pytest.raises(ValueError,match='tensor not bitwise'):
        run.validate_reproduction(actual,previous,new,old)


def test_replay_rejects_changed_training_loss(modules,tmp_path):
    _,run=modules;old=tmp_path/'old';new=tmp_path/'new'
    previous=replay_fixture(old);actual=replay_fixture(new)
    (new/'metrics.jsonl').write_text((new/'metrics.jsonl').read_text().replace('"ce": 2.0','"ce": 2.1'))
    with pytest.raises(ValueError,match='trajectory changed'):
        run.validate_reproduction(actual,previous,new,old)


def test_missing_cases_prevent_report_success(modules,tmp_path,monkeypatch):
    plan_module,run=modules;plan,extra=plan_module.build_plan(original_plan(),dict(validation=273,test=285))
    follow=dict(evaluations=[dict(case=c,origin='new') for c in plan['cases']])
    monkeypatch.setattr(run,'verify',lambda root:(follow,tmp_path/'source',plan,SimpleNamespace()))
    with pytest.raises(RuntimeError,match='missing'):
        run.report(tmp_path)
    assert json.loads((tmp_path/'INCOMPLETE.json').read_text())['complete'] is False
    assert not (tmp_path/'REPORT.json').exists()
