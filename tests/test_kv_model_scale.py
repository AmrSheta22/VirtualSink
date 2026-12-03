import sys
from pathlib import Path
import torch
from transformers import GPTNeoXConfig,GPTNeoXForCausalLM
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run_kv_model_scale import parameter_count,capture_parallel


def test_parameter_count_scales_with_architecture():
    assert parameter_count({'num_hidden_layers':24,'hidden_size':1024})==196608
    assert parameter_count({'num_hidden_layers':24,'hidden_size':2048})==393216


def test_parallel_raw_capture_head128_and_causal_tokens():
    torch.manual_seed(11)
    model=GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=64,hidden_size=256,num_hidden_layers=2,num_attention_heads=2,intermediate_size=512,max_position_embeddings=32,rotary_pct=.25,attention_dropout=0.,hidden_dropout=0.)).eval()
    a=capture_parallel(model,torch.tensor([1,2,3,4]));b=capture_parallel(model,torch.tensor([1,7,8,9]))
    for p,q in zip(a,b):
        for k in ['key','value']:
            assert p[k].shape==(2,4,128)
            torch.testing.assert_close(p[k][:,0],q[k][:,0],atol=1e-7,rtol=1e-6)
    assert not torch.equal(a[-1]['value'][:,1:],b[-1]['value'][:,1:])
    assert all(not l.attention.query_key_value._forward_hooks for l in model.gpt_neox.layers)
