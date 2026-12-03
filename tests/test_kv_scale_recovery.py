import ast
import gc
import json
import math
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock
import numpy as np
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from kv_scale_recovery import finite_errors,reconcile_metrics

@pytest.mark.parametrize('bad',[float('nan'),float('inf'),-float('inf')])
@pytest.mark.parametrize('side',['cached','parallel'])
def test_nonfinite_never_reports_zero_error(bad,side):
    a=torch.tensor([1.,2.,3.]);b=a.clone()
    (a if side=='cached' else b)[0]=bad
    with pytest.raises(ValueError,match='Nonfinite'):finite_errors(a,b,torch.tensor([1]))

def test_zero_denominator_rejected():
    with pytest.raises(ValueError,match='denominator'):finite_errors(torch.ones(3),torch.zeros(3))

def test_finite_arithmetic_unchanged():
    a=torch.tensor([1.,2.,3.]);b=a+.01;t=torch.tensor([1])
    x=finite_errors(a,b,t)
    assert x==[(a-b).abs().max().item(),((a-b).norm()/b.norm()).item(),abs(torch.nn.functional.cross_entropy(a[None],t).item()-torch.nn.functional.cross_entropy(b[None],t).item())]

def test_log_rollbacks_preserve_evidence_and_do_not_double_count(tmp_path):
    p=tmp_path/'metrics.jsonl';raw=''.join(json.dumps({'step':i,'lm_ce':3.})+'\n' for i in range(1,101));p.write_text(raw);original=p.read_bytes()
    info=reconcile_metrics(p,64)
    assert info['replayed_update_records']==list(range(65,101))
    assert next((tmp_path/'recovery-evidence').glob('metrics-*')).read_bytes()==original
    with p.open('a') as f:
        for i in range(65,101):f.write(json.dumps({'step':i,'lm_ce':3.})+'\n')
    assert [json.loads(x)['step'] for x in p.read_text().splitlines()]==list(range(1,101))
    reconcile_metrics(p,100);assert len(p.read_text().splitlines())==100

def test_conflicting_duplicates_block_recovery(tmp_path):
    p=tmp_path/'metrics.jsonl';p.write_text('{"step":1,"lm_ce":2}\n{"step":1,"lm_ce":3}\n')
    raw=p.read_bytes()
    with pytest.raises(ValueError,match='Conflicting'):reconcile_metrics(p,1)
    assert p.read_bytes()==raw

def test_truncated_tail_and_missing_prefix(tmp_path):
    p=tmp_path/'metrics.jsonl';p.write_text('{"step":1}\n{')
    assert reconcile_metrics(p,1)['truncated_tail']
    with pytest.raises(ValueError,match='Missing'):reconcile_metrics(p,2)

def functions(names,namespace):
    path=Path(__file__).resolve().parents[1]/'hpc/run_kv_scale.py'
    tree=ast.parse(path.read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace

def test_final_step_resume_reaches_qualification_without_optimization(tmp_path):
    root=tmp_path;folder=root/'training/values-v1e-4-1729';folder.mkdir(parents=True)
    (root/'validation.json').write_text('{}');(folder/'resume.pt').write_bytes(b'mock')
    model=MagicMock();model.named_parameters.return_value=[];fake=MagicMock()
    fake.load.side_effect=lambda *a,**k:dict(identity=json.loads((folder/'identity.json').read_text()),memory={},optimizer={},scheduler={},step=1024,elapsed=0,cpu_rng=None,cuda_rng=None)
    fake.save.side_effect=lambda obj,p:Path(p).write_bytes(b'mock')
    case=dict(seed=1729,arm='values',value_rate=1e-4,label=folder.name)
    fnp=MagicMock();fnp.random.RandomState=np.random.RandomState;fnp.arange=np.arange;fnp.save=np.save
    ns=dict(metadata=lambda r:{'train_path':str(root/'train.bin')},training_cases=lambda:[case],torch=fake,setup=lambda *a:(model,[]),memory_state=lambda m:{},backbone_hash=lambda m:'same',KEY_RATE=1e-4,schedule_factor=lambda s:1,TRAIN_BLOCKS=2048,BLOCK=2048,STEPS=1024,np=fnp,sha=lambda p:'digest',json=json,ASSETS=root,write=lambda p,o:p.write_text(json.dumps(o)),validation=lambda *a:0.,group_norm=lambda p:0.,time=time,gc=gc,math=math,reconcile_metrics=MagicMock(),qualify=MagicMock())
    functions(['train'],ns)['train'](root,0)
    ns['qualify'].assert_called_once_with(root,0)
    fake.optim.AdamW.return_value.step.assert_not_called()
    assert (folder/'qualification-input.json').exists()

def test_qualification_is_repeatable_and_retains_failure(tmp_path):
    import datetime
    folder=tmp_path/'training/case';folder.mkdir(parents=True);(folder/'final.pt').write_bytes(b'checkpoint')
    summary={'identity':{'case':{'label':'case'},'source_sha256':'digest','prepared_sha256':'digest'},'steps':1024,'final_sha256':'digest'}
    (folder/'qualification-input.json').write_text(json.dumps(summary))
    result={'cached_oracle_passed':True,'mixed_original_thresholds_passed':False}
    oracle=MagicMock(side_effect=[ValueError('bad logits'),result,result])
    clock=MagicMock();clock.datetime.now.return_value=datetime.datetime(2026,11,9,tzinfo=datetime.timezone.utc);clock.timezone.utc=datetime.timezone.utc
    ns=dict(metadata=lambda r:None,training_cases=lambda:[{'label':'case'}],json=json,STEPS=1024,sha=lambda p:'digest',datetime=clock,oracle=oracle,write=lambda p,o:p.write_text(json.dumps(o)))
    f=functions(['qualify'],ns)['qualify']
    with pytest.raises(ValueError):f(tmp_path,0)
    f(tmp_path,0);f(tmp_path,0)
    records=[json.loads(p.read_text()) for p in (folder/'qualification-attempts').glob('*.json')]
    assert len(records)==3 and sum(r['status']=='failed' for r in records)==1
    assert not json.loads((folder/'oracle.json').read_text())['mixed_original_thresholds_passed']
    assert (folder/'final.pt').read_bytes()==b'checkpoint'
