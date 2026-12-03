import sys
from pathlib import Path
import pytest
import torch
from transformers import GPTNeoXConfig,GPTNeoXForCausalLM
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'src'),str(Path(__file__).resolve().parents[1]/'hpc')]
from virtualsink.uptraining.prefix_kv import install,PrefixKVDecoder
from run_kv_model_scale import capture_parallel


@pytest.mark.parametrize('slots',[1,4,8])
def test_slots_count_budget_eviction_and_parallel_parity(slots):
    torch.manual_seed(37)
    model=GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=32,hidden_size=32,
        num_hidden_layers=2,num_attention_heads=2,intermediate_size=64,
        max_position_embeddings=64,rotary_pct=.25,attention_dropout=0.,hidden_dropout=0.)).eval()
    pairs=capture_parallel(model,torch.arange(1,slots+1))
    install(model,[(p['key'],p['value']) for p in pairs],capacity=12)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==2*2*32*slots
    ids=torch.randint(0,32,(28,))
    with torch.no_grad():
        expected=model(ids[None],use_cache=False).logits[0]
        decoder=PrefixKVDecoder(model,capacity=12)
        for i,t in enumerate(ids):
            actual=decoder.step(t)
            torch.testing.assert_close(actual,expected[i],atol=2e-5,rtol=1e-4)
            assert all(k.shape[2]+slots<=12 for k,v in decoder.cache)
        assert all(k.shape[2]==12-slots for k,v in decoder.cache)
    model.zero_grad();loss=model(ids[None],use_cache=False).logits.square().mean();loss.backward()
    for layer in model.gpt_neox.layers:
        for v in [layer.attention.virtual_keys,layer.attention.virtual_values]:
            assert v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum()>0
