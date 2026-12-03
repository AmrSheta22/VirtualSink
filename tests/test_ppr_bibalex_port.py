"""Same sparse-reader checks under the explicitly registered K80 API adapter."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
isolated=ROOT/'artifacts/ppr-hf451-libs'
if isolated.exists():sys.path.insert(0,str(isolated))
sys.path.insert(0,str(ROOT/'hpc'))

import torch
from ppr_bibalex_port import legacy_math,math_compat
legacy_math()
import test_ppr_sparse_reader as original
from transformers import Qwen2Config,Qwen2ForCausalLM


def tiny_eager():
    torch.manual_seed(41)
    cfg=Qwen2Config(vocab_size=48,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
        num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=128,rope_theta=10000.,
        use_sliding_window=False,sliding_window=None,attention_dropout=0.)
    cfg._attn_implementation='eager'
    return Qwen2ForCausalLM(cfg).float().eval().requires_grad_(False)


original.tiny=tiny_eager
from test_ppr_sparse_reader import (
    test_gathered_swa_matches_independent_dense_mask,
    test_direct_is_exact_token_max_with_per_head_scores_and_causal_candidates,
    test_context_is_swa_only_and_cached_query_matches_packed_suffix,
    test_oracle_and_direct_get_identical_swa_context_and_local_is_not_full_attention,
)


def test_contiguous_math_adapter_handles_noncontiguous_multi_batch_inputs():
    q=torch.randn(1,2,3,4,8).transpose(1,2);k=torch.randn(1,3,2,7,8);v=torch.randn_like(k)
    bias=torch.randn(1,3,2,4,7)
    wrapped=math_compat(torch.nn.functional.scaled_dot_product_attention)
    actual=wrapped(q,k,v,attn_mask=bias,scale=8**-.5)
    expected=(q@k.transpose(-1,-2)*8**-.5+bias).softmax(-1)@v
    torch.testing.assert_close(actual,expected)
