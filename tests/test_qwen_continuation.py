import copy,io,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from qwen_continuation_plan import cases,factor,replay_order,restart_optimizer,PEAK

def test_positive_schedule_and_paired_seed_mapping():
    assert factor(0)==1 and abs(factor(1024)-.1)<1e-15
    assert all(factor(i)>0 and factor(i)>=factor(i+1) for i in range(1024))
    for pair in [cases()[:2],cases()[2:]]:assert pair[0]['size']==pair[1]['size'] and [x['seed'] for x in pair]==[1729,1730]

def test_balanced_replay_resolves_to_original_physical_blocks():
    semantic=np.column_stack((np.arange(8192)%3,np.arange(8192)))
    for seed in [1729,1730]:
        order,selected=replay_order(semantic,seed);original=np.random.RandomState(seed).permutation(np.arange(1,8193));inverse=np.empty(8193,dtype=int);inverse[original]=np.arange(8192)
        assert np.array_equal(semantic[inverse[order]],selected)
        assert np.bincount(selected[:,0],minlength=3).tolist()==[683,683,682]
        assert len(set(order.tolist()))==2048 and np.array_equal(replay_order(semantic,seed)[0],order)

def test_restart_preserves_adam_moments_and_continuation_resume():
    def setup():
        p=torch.nn.Parameter(torch.tensor([.5,-.25]));o=torch.optim.AdamW([{'params':[p],'lr':.003,'name':'values'}],weight_decay=0.,foreach=False);return p,o
    p,o=setup()
    for _ in range(4):o.zero_grad();p.square().sum().backward();o.step()
    saved=copy.deepcopy(o.state_dict());before=p.detach().clone();s=restart_optimizer(o,saved)
    assert o.param_groups[0]['lr']==PEAK['values'] and int(o.state[p]['step'])==4
    assert torch.equal(o.state[p]['exp_avg'],saved['state'][0]['exp_avg']) and torch.equal(o.state[p]['exp_avg_sq'],saved['state'][0]['exp_avg_sq'])
    o.zero_grad();p.square().sum().backward();o.step();s.step();assert int(o.state[p]['step'])==5 and not torch.equal(p,before)
    blob=io.BytesIO();torch.save({'p':p.detach(),'o':o.state_dict(),'s':s.state_dict()},blob);blob.seek(0);ck=torch.load(blob)
    q,oo=setup();ss=restart_optimizer(oo,saved)
    with torch.no_grad():q.copy_(ck['p'])
    oo.load_state_dict(ck['o']);ss.load_state_dict(ck['s'])
    for v,opt,sch in [(p,o,s),(q,oo,ss)]:opt.zero_grad();v.square().sum().backward();opt.step();sch.step()
    assert torch.equal(p,q) and s.state_dict()==ss.state_dict() and int(oo.state[q]['step'])==6
