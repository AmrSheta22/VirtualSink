import sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from test_preallocated_prefix_kv import make_tiny_legacy_model
from virtualsink.uptraining.prefix_kv import capture
from virtualsink.uptraining.preallocated_prefix_kv import PreallocatedPrefixKVDecoder
from virtualsink.uptraining.distinct_preallocated_kv import SeparateVirtualKVDecoder,PackedSplitAttentionDecoder
from diagnose_sink_determinism import ChronologicalDecoder,poison


@pytest.mark.parametrize('capacity,slots',[(8,4),(17,1)])
@pytest.mark.parametrize('cls',[PreallocatedPrefixKVDecoder,PackedSplitAttentionDecoder,SeparateVirtualKVDecoder,ChronologicalDecoder])
def test_nan_poison_and_exact_raw_kv_history_rule_out_unwritten_reads_or_wrong_eviction(capacity,slots,cls):
    torch.set_num_threads(1)
    model=make_tiny_legacy_model(97);prefix=torch.arange(slots)+3;pairs=capture(model,prefix)
    decoder=cls(model,pairs,capacity);poison(decoder)
    history=[[] for _ in model.gpt_neox.layers];handles=[]
    for layer_index,layer in enumerate(model.gpt_neox.layers):
        def hook(module,args,output,i=layer_index,a=layer.attention):
            q,k,v=output.view(1,1,a.num_attention_heads,3*a.head_size).permute(0,2,1,3).chunk(3,-1)
            history[i].append((k.detach().clone(),v.detach().clone()))
        handles.append(layer.attention.query_key_value.register_forward_hook(hook))
    tokens=torch.randint(0,64,(3*decoder.ring_size+7,))
    for token in tokens:
        logits=decoder.step(token);assert torch.isfinite(logits).all()
        length=min(decoder.steps,decoder.ring_size);order=torch.arange(length)
        if decoder.steps>=decoder.ring_size:order=(order+decoder.steps%decoder.ring_size)%decoder.ring_size
        offset=0 if isinstance(decoder,SeparateVirtualKVDecoder) else slots
        for layer_index,(key,value) in enumerate(decoder.cache):
            expected_k=torch.cat([kv[0] for kv in history[layer_index][-length:]],2)
            expected_v=torch.cat([kv[1] for kv in history[layer_index][-length:]],2)
            assert torch.equal(key[:,:,offset:offset+length].index_select(2,order),expected_k)
            assert torch.equal(value[:,:,offset:offset+length].index_select(2,order),expected_v)
    for handle in handles:handle.remove()
