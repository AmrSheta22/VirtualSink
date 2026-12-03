import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from test_preallocated_prefix_kv import make_tiny_legacy_model
from virtualsink.uptraining.prefix_kv import capture
from virtualsink.uptraining.neox_streaming import NeoXDecoder
from virtualsink.uptraining.preallocated_prefix_kv import PreallocatedPrefixKVDecoder
from virtualsink.uptraining.distinct_preallocated_kv import PackedSplitAttentionDecoder,SeparateVirtualKVDecoder,joint_split_attention
from verify_distinct_sinks import PackedArenaDecoder


@pytest.mark.parametrize('capacity,slots',[(8,1),(8,4),(17,4),(32,1),(32,4)])
@pytest.mark.parametrize('seed',[31,97])
def test_all_layouts_preserve_causality_prefix_and_positions_for_many_wraps(capacity,slots,seed):
    torch.set_num_threads(1)
    model=make_tiny_legacy_model(seed);prefix=torch.arange(slots)+3;pairs=capture(model,prefix)
    teacher=NeoXDecoder(model,capacity=capacity,prefix=slots,rebase=True)
    for token in prefix:teacher.step(token)
    decoders=[cls(model,pairs,capacity) for cls in [PreallocatedPrefixKVDecoder,PackedSplitAttentionDecoder,SeparateVirtualKVDecoder,PackedArenaDecoder]]
    tokens=torch.randint(0,64,(3*(capacity-slots+1)+9,))
    for token in tokens:
        expected=teacher.step(token)
        for decoder in decoders:
            torch.testing.assert_close(decoder.step(token),expected,atol=2e-6,rtol=1e-5)
    for decoder in decoders:
        assert decoder.logical_saved_bytes()==2*2*capacity*32*4
    assert len({t.storage().data_ptr() for t in decoders[-1].all_cache_tensors()})==1


@pytest.mark.parametrize('scale',[1.,80.])
def test_split_banks_have_one_joint_softmax_not_independent_normalizations(scale):
    torch.set_num_threads(1);torch.manual_seed(219115)
    q=torch.randn(2,3,1,8)*scale
    # Views are deliberately strided, matching packed-prefix control.
    k=torch.randn(2,3,15,8);v=torch.randn_like(k)
    pk,rk=k[:,:,:4],k[:,:,4:];pv,rv=v[:,:,:4],v[:,:,4:]
    a=SimpleNamespace(norm_factor=1/(8**.5))
    expected=((q@k.transpose(-1,-2))*a.norm_factor).softmax(-1)@v
    actual=joint_split_attention(a,q,pk,pv,rk,rv)
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=1e-5)
