import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
isolated=ROOT/'artifacts/ppr-hf451-libs'
if isolated.exists():sys.path.insert(0,str(isolated))
sys.path.insert(0,str(ROOT/'hpc'))
import numpy as np
import pytest
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from ppr_hf_reference import HFDecoder,install_reference
from ppr_sink_measurement import Observer,install_measured,attention_measurements,save_trace


def tiny():
    torch.manual_seed(33)
    config=Qwen2Config(vocab_size=48,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
        num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=512,sliding_window=None)
    config._attn_implementation='sdpa'
    model=Qwen2ForCausalLM(config).float().eval().requires_grad_(False)
    pairs=[(torch.randn(1,1,4,8),torch.randn(1,1,4,8)) for _ in range(2)]
    return model,pairs


def test_mass_decomposition_and_zero_value_isolation():
    torch.manual_seed(2);q=torch.randn(1,2,1,8);k=torch.randn(1,2,9,8);v=torch.randn_like(k)
    logits=torch.randn(1,2,1,4);values=torch.randn(1,2,4,8)
    a=attention_measurements(q,k,v,logits,values,{'evidence':[1,3]})
    z=attention_measurements(q,k,v,logits,torch.zeros_like(values),{'evidence':[1,3]})
    off=attention_measurements(q,k,v,None,values,{'evidence':[1,3]})
    torch.testing.assert_close(a['sink_mass'],z['sink_mass'],atol=0,rtol=0)
    torch.testing.assert_close(a['sink_mass']+a['real_mass'],torch.ones_like(a['sink_mass']))
    torch.testing.assert_close(a['actual_evidence'],a['real_mass']*a['real_conditional_evidence'])
    assert (z['injection_norm']==0).all() and (off['sink_mass']==0).all()
    assert a['mass_identity_max_error']<1e-6
    with pytest.raises(ValueError,match='nonfinite actual'):
        attention_measurements(q,k,v,logits,values,{},actual_output=torch.full_like(q,float('nan')))


@pytest.mark.parametrize('mode',['clamped','off'])
def test_observation_preserves_audited_logits_and_cached_decode(mode,tmp_path):
    model,pairs=tiny();ids=[1,2,3,4,5,6,7]
    install_reference(model,pairs if mode=='clamped' else None)
    ref=HFDecoder(model);expected=ref.run(ids);next_expected=ref.run([8],True)
    obs=Observer();obs.reset(4,{'evidence_union':[1,2]});install_measured(model,pairs,mode,obs)
    actual=HFDecoder(model);torch.testing.assert_close(actual.run(ids),expected,atol=0,rtol=0)
    obs.phase='generation';torch.testing.assert_close(actual.run([8],True),next_expected,atol=0,rtol=0)
    result=save_trace(obs,tmp_path/'trace.npz')
    assert result['reconstruction_allclose'] and result['shape']==[2,2,4]
    assert result['last_question']['sink_mass']==0 if mode=='off' else result['last_question']['sink_mass']>0


def test_values_do_not_change_first_layer_mass_and_absolute_policy_changes_it():
    model,pairs=tiny();before=[(k.clone(),v.clone()) for k,v in pairs]
    ids=[i%48 for i in range(140)];observations={}
    for mode in ('clamped','zero_value','absolute'):
        obs=Observer();obs.reset(136,{});install_measured(model,pairs,mode,obs);HFDecoder(model).run(ids)
        observations[mode]=obs.records[0]['arrays']['sink_mass']
    np.testing.assert_array_equal(observations['clamped'],observations['zero_value'])
    assert not np.allclose(observations['clamped'],observations['absolute'],atol=1e-8,rtol=1e-8)
    for (a,b),(c,d) in zip(pairs,before):assert torch.equal(a,c) and torch.equal(b,d)


def test_measurement_masks_future_keys_and_skips_candidate_calls():
    model,pairs=tiny();obs=Observer();obs.reset(0,{'evidence_union':[0]})
    install_measured(model,pairs,'clamped',obs);HFDecoder(model).run([1,2,3,4])
    assert all(r['arrays']['real_conditional_evidence_union'][0,0]==pytest.approx(1.) for r in obs.records)
    count=len(obs.records);obs.phase='candidate';HFDecoder(model).run([1,2,3,4]);assert len(obs.records)==count


def test_far_and_near_answer_groups_match_inserted_tokens():
    import os
    from tokenizers import Tokenizer
    from ppr_clean_benchmark import build_dataset,materialize
    from ppr_sink_measurement import evidence_groups
    path=Path(os.environ.get('PPR_CLEAN_TOKENIZER',ROOT/'artifacts/swa-weak-diffusion-20261105-r1/tokenizer.json'))
    if not path.exists():pytest.skip('pinned tokenizer absent')
    tokenizer=Tokenizer.from_file(str(path));encode=lambda x:tokenizer.encode(x,add_special_tokens=False).ids
    data=build_dataset(encode,backgrounds_per_family=1,readout='qa-v2',seed_start=870000)
    for unit in data['units']:
        cell=unit['cells'][0]
        for near in (False,True):
            rendered=materialize(unit,cell,unit['labels'][0],encode,near=near);rendered['near_copy']=near
            groups=evidence_groups(unit,cell,unit['labels'][0],tokenizer,rendered)
            assert groups['far_answer'] and bool(groups['near_answer'])==near
            for name in ('far_answer','near_answer'):
                if groups[name]:
                    text=tokenizer.decode([rendered['input_ids'][p] for p in groups[name]])
                    assert unit['answer_texts'][unit['labels'][0]] in text
            assert len(groups['evidence_union'])==len(set(groups['evidence_union']))
