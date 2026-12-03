import sys
from pathlib import Path
import pytest
import torch
from transformers import GPTNeoXConfig,GPTNeoXForCausalLM
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'hpc'),str(Path(__file__).resolve().parents[1]/'src')]
from reference_math_prefix import ReferenceMathPrefixDecoder
from virtualsink.uptraining.prefix_kv import install,PrefixKVDecoder


@pytest.mark.parametrize('slots',[1,4,8])
def test_combined_math_preserves_cache_positions_and_function(slots):
    torch.manual_seed(21)
    model=GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=32,hidden_size=32,num_hidden_layers=2,
        num_attention_heads=2,intermediate_size=64,max_position_embeddings=64,rotary_pct=.5,
        attention_dropout=0.,hidden_dropout=0.)).eval()
    pairs=[(torch.randn(2,slots,16)*.1,torch.randn(2,slots,16)*.1) for _ in range(2)]
    install(model,pairs,capacity=12)
    old=PrefixKVDecoder(model,12);new=ReferenceMathPrefixDecoder(model,12,probe_positions=[4,15])
    before={n:v.detach().clone() for n,v in model.named_parameters()}
    for token in torch.randint(0,32,(29,)):
        a,b=old.step(token),new.step(token)
        torch.testing.assert_close(a,b,atol=2e-5,rtol=1e-4)
        assert all(k.shape[2]<=12-slots for k,v in new.cache)
    assert len(new.math_probes)==4
    assert new.usage().shape==(2,2,slots)
    assert all(torch.equal(v,before[n]) for n,v in model.named_parameters())
