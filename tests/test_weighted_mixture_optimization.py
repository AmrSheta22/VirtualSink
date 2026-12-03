import sys
from pathlib import Path
import torch
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'hpc'),str(Path(__file__).resolve().parents[1]/'src')]
from residual_kv_generator import ResidualKVGenerator,materialize
from weighted_mixture_plan import cases,choose,schedule,final_policies


def test_frozen_search_and_selection():
    assert len(cases())==20 and all(c['steps']==4096 for c in cases())
    assert choose({'base':2.,'k-low':2.-.0000005})=='base'
    assert choose({'base':2.,'k-low':1.99})=='k-low'
    assert len(final_policies({'direct':'base','mlp':'base'}))==6
    assert len(final_policies({'direct':'k-low','mlp':'v-high'}))==10
    assert schedule(0)==0 and schedule(100)==1 and schedule(4096)==0


def test_zero_residual_then_hidden_gradient_and_export():
    from transformers import GPTNeoXConfig,GPTNeoXForCausalLM
    from virtualsink.uptraining.prefix_kv import install,PrefixKVDecoder
    torch.manual_seed(41)
    config=GPTNeoXConfig(vocab_size=32,hidden_size=32,num_hidden_layers=2,num_attention_heads=2,
                        intermediate_size=64,max_position_embeddings=64,rotary_pct=.5)
    m=GPTNeoXForCausalLM(config).eval();pairs=[{'key':torch.randn(2,1,16),'value':torch.randn(2,1,16)} for _ in range(2)]
    install(m,[(p['key'],p['value']) for p in pairs],capacity=12)
    generator=ResidualKVGenerator(pairs,1729,latent=8,hidden=16);m.add_module('prefix_generator',generator)
    generator.bind(m)
    assert all(torch.equal(p['key'],q['key']) and torch.equal(p['value'],q['value']) for p,q in zip(pairs,generator.pairs()))
    optimizer=torch.optim.AdamW(generator.parameters(),lr=.001,weight_decay=0.,foreach=False)
    m.gradient_checkpointing_enable();m.enable_input_require_grads();tokens=torch.randint(0,32,(1,19))
    for step in range(2):
        optimizer.zero_grad();m.train()
        for _ in range(2):
            generator.bind(m);loss=m(tokens,use_cache=False).logits.square().mean()/2;loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in generator.parameters())
        if step==0:assert all(net[0].weight.grad.abs().sum()==0 for net in generator.keys)
        else:assert all(net[0].weight.grad.abs().sum()>0 for net in generator.keys)
        optimizer.step()
    generator.bind(m);m.eval();state=materialize(m)
    with torch.no_grad():expected=m(tokens,use_cache=False).logits
    fresh=GPTNeoXForCausalLM(config).eval();base={k:v for k,v in m.state_dict().items() if not k.startswith('prefix_generator.')};fresh.load_state_dict(base,strict=False)
    install(fresh,[(p['key'],p['value']) for p in pairs],capacity=12);fresh.load_state_dict(state,strict=False)
    with torch.no_grad():torch.testing.assert_close(fresh(tokens,use_cache=False).logits,expected,atol=1e-6,rtol=1e-5)
    assert len(state)==4 and all(v.shape==(2,1,16) for v in state.values())
