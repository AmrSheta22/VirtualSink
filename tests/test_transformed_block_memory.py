import copy
import torch
from test_block_memory import tiny
from virtualsink.uptraining.transformed_block_memory import TransformedBlockMemoryLM


def upgraded():
    old=tiny().eval()
    model=TransformedBlockMemoryLM(copy.deepcopy(old.base),3,3).eval()
    for a,b in zip(model.memory,old.memory):
        a.load_state_dict(b.state_dict(),strict=False)
    return old,model

@torch.no_grad()
def test_identity_and_streaming():
    old,model=upgraded();tokens=torch.randint(0,23,(2,19))
    full=model(tokens).hidden
    torch.testing.assert_close(full,old(tokens).hidden,rtol=2e-5,atol=2e-6)
    a=model(tokens[:,:11]);b=model(tokens[:,11:],a.state)
    torch.testing.assert_close(full,torch.cat((a.hidden,b.hidden),1),rtol=2e-5,atol=2e-6)

def test_answer_gradient_reaches_read_matrices_after_detach():
    _,model=upgraded()
    state=model(torch.randint(0,23,(1,18))).state.detach()
    out=model(torch.tensor([[3]]),state)
    model.base.lm_head(out.hidden).square().mean().backward()
    for bank in model.memory:
        for p in (bank.key_matrix,bank.value_matrix):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
