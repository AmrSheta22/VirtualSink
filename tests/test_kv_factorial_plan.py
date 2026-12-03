import sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from kv_factorial_plan import select_parameters,training_cases,evaluation_cases,evaluation_policies


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__();self.backbone=torch.nn.Parameter(torch.ones(3))
        self.attention=torch.nn.Module()
        self.attention.virtual_keys=torch.nn.Parameter(torch.ones(2,4,8))
        self.attention.virtual_values=torch.nn.Parameter(torch.ones(2,4,8))


@pytest.mark.parametrize('arm,keys,values',[('frozen',False,False),('keys',True,False),('values',False,True),('joint',True,True)])
def test_optimizer_cannot_change_backbone_or_inactive_memory(arm,keys,values):
    m=Toy();selected=select_parameters(m,arm)
    assert m.attention.virtual_keys.requires_grad==keys
    assert m.attention.virtual_values.requires_grad==values
    assert not m.backbone.requires_grad
    before={n:p.detach().clone() for n,p in m.named_parameters()}
    if selected:
        opt=torch.optim.AdamW(selected,lr=.1,weight_decay=0.)
        (m.backbone.sum()+m.attention.virtual_keys.square().sum()+m.attention.virtual_values.square().sum()).backward();opt.step()
    for n,p in m.named_parameters():assert torch.equal(p,before[n])== (not p.requires_grad)


def test_three_matched_seeds_and_unique_policy_book_cells():
    cases=training_cases();assert len(cases)==len(set(cases))==9
    assert len(evaluation_policies())==11
    ev=evaluation_cases();assert len(ev)==len(set(ev))==132
    assert [s for s,a in cases if a=='keys']==[s for s,a in cases if a=='values']==[s for s,a in cases if a=='joint']
