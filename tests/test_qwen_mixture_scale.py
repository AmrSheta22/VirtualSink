import io,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from qwen_mixture_scale_plan import cases,factor,choose,STEPS


def test_seed_pair_node_mapping_and_no_warmup():
    rows=cases();assert len(rows)==8
    for pair in range(4):
        a,b=rows[2*pair:2*pair+2];assert a['size']==b['size'] and a['rate']==b['rate'] and [a['seed'],b['seed']]==[1729,1730]
    assert factor(0)==1. and factor(STEPS)==0. and factor(STEPS//2)==.5
    assert choose({'x3':2.,'x10':2.-.0000005})=='x3'


def test_high_initial_rate_and_optimizer_scheduler_resume():
    def setup():
        p=torch.nn.Parameter(torch.tensor([.5,-.25]));o=torch.optim.AdamW([{'params':[p],'lr':.01}],weight_decay=0.,foreach=False);s=torch.optim.lr_scheduler.LambdaLR(o,factor);return p,o,s
    def update(p,o,s):
        o.zero_grad();p.square().sum().backward();o.step();s.step()
    p,o,s=setup();assert o.param_groups[0]['lr']==.01;initial=p.detach().clone();update(p,o,s);assert not torch.equal(initial,p)
    blob=io.BytesIO();torch.save({'p':p.detach(),'o':o.state_dict(),'s':s.state_dict()},blob);blob.seek(0);saved=torch.load(blob)
    q,oo,ss=setup()
    with torch.no_grad():q.copy_(saved['p'])
    oo.load_state_dict(saved['o']);ss.load_state_dict(saved['s']);update(p,o,s);update(q,oo,ss)
    assert torch.equal(p,q) and s.state_dict()==ss.state_dict()
