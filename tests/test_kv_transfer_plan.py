import ast,gc,json,math,sys,time
from pathlib import Path
from unittest.mock import MagicMock
import numpy as np
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from kv_scale_recovery import finite_errors,reconcile_metrics


def test_qwen_final_step_resume_qualifies_without_optimizer(tmp_path):
    source=Path(__file__).resolve().parents[1]/'hpc/run_qwen_full_kv_transfer.py';tree=ast.parse(source.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train')
    case={'seed':1729,'arm':'values','value_rate':.0001,'label':'values-v1e-4-1729'};folder=tmp_path/'qwen/training'/case['label'];folder.mkdir(parents=True);(folder/'resume.pt').write_bytes(b'mock');(tmp_path/'qwen/validation.json').write_text('{}')
    model=MagicMock();model.named_parameters.return_value=[];fake=MagicMock();fake.save.side_effect=lambda obj,p:Path(p).write_bytes(b'mock');fake.load.side_effect=lambda *a,**k:{'identity':json.loads((folder/'identity.json').read_text()),'memory':{},'optimizer':{},'scheduler':{},'step':1024,'elapsed':0,'cpu_rng':None,'cuda_rng':None}
    fnp=MagicMock();fnp.random.RandomState=np.random.RandomState;fnp.arange=np.arange;fnp.save=np.save
    ns=dict(cases=lambda:[case],torch=fake,setup=lambda *a:model,memory=lambda m:{},backbone=lambda m:'base',norm=lambda *a:0.,np=fnp,json=json,sha=lambda p:'digest',write=lambda p,o:p.write_text(json.dumps(o)),factor=lambda s:1.,manifest=lambda r:{'qwen_train_path':'mock'},reconcile_metrics=MagicMock(),time=time,math=math,gc=gc,qualify=MagicMock())
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),ns);ns['train'](tmp_path,0);ns['qualify'].assert_called_once_with(tmp_path,0);fake.optim.AdamW.return_value.step.assert_not_called()

def test_new_model_rate_plan_is_bounded_and_paired():
    source=Path(__file__).resolve().parents[1]/'hpc/run_qwen_full_kv_transfer.py';tree=ast.parse(source.read_text());names=['tag','cases'];ns={'SEEDS':[1729,1730,1731],'RATES':[.0001,.001]}
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),str(source),'exec'),ns);cases=ns['cases']();assert len(cases)==12 and len({x['label'] for x in cases})==12
    assert all(sum(x['seed']==s and x['arm']==a for x in cases)==2 for s in [1729,1730,1731] for a in ['values','joint'])

def test_nonfinite_validation_and_rollback_are_not_silent(tmp_path):
    with pytest.raises(ValueError):finite_errors(torch.ones(3),torch.full((3,),float('nan')))
    p=tmp_path/'metrics.jsonl';p.write_text(''.join(json.dumps({'step':i})+'\n' for i in range(1,101)));record=reconcile_metrics(p,64);assert record['replayed_update_records']==list(range(65,101));assert len(p.read_text().splitlines())==64
