import copy
import pytest
import torch
from virtualsink.uptraining.native import NativeLM
from virtualsink.uptraining.alternating_windows import configure
from virtualsink.uptraining.frozen_window_sinks import capture_prefix
from virtualsink.uptraining.qwen_full_kv import install,Decoder,DeltaReference


def model():
    torch.manual_seed(73)
    m=NativeLM(dict(model_type='qwen2',hidden_size=16,intermediate_size=32,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,vocab_size=31,hidden_act='silu',rms_norm_eps=1e-6,rope_theta=10000.,tie_word_embeddings=True),chunk_size=3)
    configure(m,'local',32,32);return m.eval()

@pytest.mark.parametrize('capacity',[8,13])
def test_gqa_parallel_stream_and_delta_oracle_multiple_evictions(capacity):
    m=model();pairs=capture_prefix(m,torch.tensor([2,3,5,7]));install(m,pairs,capacity,'joint');ids=torch.randint(0,31,(39,))
    hidden=m.model(ids[None]).last_hidden_state[0];parallel=m.lm_head(hidden)
    decoder=Decoder(m,capacity);reference=DeltaReference(m,pairs,capacity)
    for i,t in enumerate(ids):
        value=decoder.step(t);torch.testing.assert_close(value,parallel[i],atol=2e-5,rtol=1e-4);torch.testing.assert_close(value,reference.step(t),atol=2e-5,rtol=1e-4)
        assert all(k.shape[2]<=capacity-4 for k,v in decoder.cache)
    assert m.model.layers[0].self_attn.virtual_keys.shape==(1,2,4,4)

@pytest.mark.parametrize('arm',['values','joint'])
def test_selected_gradients_inactive_keys_and_actual_update(arm):
    m=model();pairs=capture_prefix(m,torch.tensor([2,3,5,7]));install(m,pairs,8,arm)
    before={n:p.detach().clone() for n,p in m.named_parameters()};selected=[p for p in m.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(selected,lr=.01,weight_decay=0.)
    ids=torch.randint(0,31,(17,));logits=m.lm_head(m.model(ids[None]).last_hidden_state);torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,31),ids[1:]).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in selected)
    assert sum(p.grad.abs().sum() for p in selected)>0;optimizer.step()
    for n,p in m.named_parameters():
        if not p.requires_grad:assert torch.equal(p,before[n])
    assert any(not torch.equal(p,before[n]) for n,p in m.named_parameters() if p.requires_grad)

def test_prefix_not_future_text_and_unused_legacy_sinks_have_no_effect():
    m=model();pairs=capture_prefix(m,torch.tensor([2,3,5,7]));install(m,pairs,8,'joint');ids=torch.randint(0,31,(20,));b=ids.clone();b[10:]=(b[10:]+1)%31
    z=m.lm_head(m.model(ids[None]).last_hidden_state);w=m.lm_head(m.model(b[None]).last_hidden_state);torch.testing.assert_close(z[:,:10],w[:,:10])
    with torch.no_grad():
        for l in m.model.layers:l.self_attn.sink_w.fill_(1e6);l.self_attn.sink_b.fill_(1e6)
    torch.testing.assert_close(z,m.lm_head(m.model(ids[None]).last_hidden_state))
