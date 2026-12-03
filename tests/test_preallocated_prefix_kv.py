import sys
from pathlib import Path
import torch
import types
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def make_tiny_legacy_model(seed=71):
    from transformers import GPTNeoXConfig,GPTNeoXForCausalLM
    torch.manual_seed(seed)
    cfg=GPTNeoXConfig(vocab_size=64,hidden_size=32,num_hidden_layers=2,
        num_attention_heads=2,intermediate_size=64,max_position_embeddings=64,
        rotary_pct=.5,attention_dropout=0.,hidden_dropout=0.)
    model=GPTNeoXForCausalLM(cfg).eval()
    # Local Transformers is newer than the pinned K80 runtime. Supply the old
    # attention/rotary interface this project's explicit decoders use, rather
    # than modifying production code to fit an unrelated local HF API.
    class Rotary(torch.nn.Module):
        def __init__(self,dim):
            super().__init__()
            phase=torch.arange(2048).float()[:,None]*(10000.**(-torch.arange(0,dim,2).float()/dim))[None]
            phase=torch.cat((phase,phase),-1)[None,None]
            self.cos_cached=phase.cos();self.sin_cached=phase.sin()
        def forward(self,tensor,seq_len):return self.cos_cached[:,:,:seq_len],self.sin_cached[:,:,:seq_len]
    def attn(self,q,k,v,attention_mask=None,head_mask=None):
        weights=((q@k.transpose(-1,-2))*self.norm_factor).softmax(-1)
        return weights@v,weights
    for layer in model.gpt_neox.layers:
        a=layer.attention
        a.num_attention_heads=cfg.num_attention_heads
        a.rotary_emb=Rotary(a.rotary_ndims)
        a.norm_factor=1/(a.head_size**.5)
        a._attn=types.MethodType(attn,a)
    return model


def test_ring_matches_physical_prefix_and_keeps_storage_stable_through_wraps():
    from virtualsink.uptraining.prefix_kv import capture
    from virtualsink.uptraining.neox_streaming import NeoXDecoder
    from virtualsink.uptraining.preallocated_prefix_kv import PreallocatedPrefixKVDecoder
    model=make_tiny_legacy_model()
    prefix=torch.tensor([3,7,9,2]);pairs=capture(model,prefix)
    physical=NeoXDecoder(model,capacity=8,prefix=4,rebase=True)
    for token in prefix:physical.step(token)
    ring=PreallocatedPrefixKVDecoder(model,pairs,capacity=8)
    pointers=[t.data_ptr() for pair in ring.cache for t in pair]
    for i,token in enumerate(torch.tensor([1,4,6,8,12,16,17,23,31,42,13,11,9,5,2,8,7])):
        torch.testing.assert_close(ring.step(token),physical.step(token),atol=1e-6,rtol=1e-5)
        assert pointers==[t.data_ptr() for pair in ring.cache for t in pair]
        for bank,(key,value) in zip(ring.cache,pairs):
            assert torch.equal(bank[0][0,:,:4],key)
            assert torch.equal(bank[1][0,:,:4],value)
        assert ring.logical_saved_bytes()<=2*2*8*32*4


def test_separate_banks_match_packed_and_prefix_through_wraps_without_aliasing():
    from virtualsink.uptraining.prefix_kv import capture
    from virtualsink.uptraining.neox_streaming import NeoXDecoder
    from virtualsink.uptraining.distinct_preallocated_kv import PackedSplitAttentionDecoder,SeparateVirtualKVDecoder
    model=make_tiny_legacy_model();prefix=torch.tensor([3,7,9,2]);pairs=capture(model,prefix)
    reference=NeoXDecoder(model,capacity=8,prefix=4,rebase=True)
    for token in prefix:reference.step(token)
    decoders=[PackedSplitAttentionDecoder(model,pairs,8),SeparateVirtualKVDecoder(model,pairs,8)]
    addresses=[[t.data_ptr() for t in d.all_cache_tensors()] for d in decoders]
    split=decoders[1]
    for bank,recent in zip(split.memory,split.cache):
        for p,r in zip(bank,recent):
            assert p.storage().data_ptr()!=r.storage().data_ptr()
            assert p.shape[2]==4 and r.shape[2]==5
    for token in torch.tensor([1,4,6,8,12,16,17,23,31,42,13,11,9,5,2,8,7]):
        expected=reference.step(token)
        for d,ptrs in zip(decoders,addresses):
            torch.testing.assert_close(d.step(token),expected,atol=1e-6,rtol=1e-5)
            assert ptrs==[t.data_ptr() for t in d.all_cache_tensors()]
            for (k,v),(pk,pv) in zip(d.prefix_pairs(),pairs):
                assert torch.equal(k[0],pk) and torch.equal(v[0],pv)
            assert d.logical_saved_bytes()<=2*2*8*32*4
