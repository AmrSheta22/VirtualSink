import copy
import torch
from test_block_memory import tiny
from virtualsink.uptraining.semantic_memory import SemanticMemoryLM
from virtualsink.uptraining.semantic_facts import episode

def model():
    old=tiny(capacity=32)
    m=SemanticMemoryLM(copy.deepcopy(old.base),32)
    for a,b in zip(m.memory,old.memory):a.load_state_dict(b.state_dict())
    m.configure_training();return m

def test_entity_splits_and_counterfactual_binding():
    names={s:set(p for i in range(64) for p in episode(s,i)['people']) for s in ('train','validation','test')}
    assert not names['train']&names['test'] and not names['train']&names['validation'] and not names['test']&names['validation']
    a=episode('test',3);b=episode('test',3,swap=True)
    assert a['people']==b['people']
    for x,y in zip(a['questions'],b['questions']):
        assert x['question']==y['question'] and x['answer']!=y['answer']

def test_writer_gradients_with_frozen_reader_and_empty_physical_cache():
    m=model();before={n:p.clone() for n,p in m.base.named_parameters()}
    feats=m.features(torch.randint(0,23,(1,20)))
    assert all(not k.requires_grad and not v.requires_grad for k,v in feats)
    state=m.query_state([m.write(feats)])
    assert state.position==0 and all(s.key.shape[2]==0 for s in state.layers)
    out=m(torch.tensor([[1,2,3]]),state)
    m.base.lm_head(out.hidden).square().mean().backward()
    for w in m.writers:
        for p in w.parameters():assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    assert all(p.grad is None and torch.equal(p,before[n]) for n,p in m.base.named_parameters())

def test_stream_memory_keeps_direct_writer_gradient():
    m=model();features=m.features(torch.randint(0,23,(1,16)))
    first=m.write(features);blocks=[first]+[m.write(features) for _ in range(3)]
    first[0][1].retain_grad();state=m.query_state(blocks)
    assert state.layers[0].memory_key.shape[2]==12
    m.base.lm_head(m(torch.tensor([[4]]),state).hidden).sum().backward()
    assert first[0][1].grad.abs().sum()>0

@torch.no_grad()
def test_mean_control_and_checkpoint_roundtrip():
    m=model().eval();features=m.features(torch.randint(0,23,(1,16)))
    for (k,v),(a,b) in zip(features,m.write(features,False)):
        torch.testing.assert_close(a,k.mean(2,keepdim=True).expand_as(a))
    state=m.query_state([m.write(features)]);expected=m(torch.tensor([[2]]),state).hidden
    other=model().eval();other.load_state_dict(m.state_dict())
    actual=other(torch.tensor([[2]]),other.query_state([other.write(features)])).hidden
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)


def test_answer_ce_updates_writer_but_not_backbone():
    from virtualsink.uptraining.semantic_training import nll
    m=model();before={n:p.clone() for n,p in m.base.named_parameters()}
    old=m.writers[0].query.detach().clone()
    opt=torch.optim.AdamW(m.configure_training(),lr=1e-3)
    features=m.features(torch.randint(0,23,(1,16)))
    state=m.query_state([m.write(features)])
    encode=lambda text:[7,8] if text.startswith(' ') else [1,2,3]
    loss=nll(m,encode,'Question:','answer',state);loss.backward()
    for w in m.writers:
        for param in w.parameters():assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum()>0
    opt.step()
    assert not torch.equal(old,m.writers[0].query)
    assert all(torch.equal(p,before[n]) for n,p in m.base.named_parameters())
