"""Checkpoint loading, frozen weights, bias-only interventions and failure gates."""
from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch


@pytest.fixture
def diagnostic():
    path = Path(__file__).resolve().parents[1]/'hpc/evaluate_ppr_gate_crossover.py'
    spec = importlib.util.spec_from_file_location('gate_crossover_test_runtime', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def model_and_adapter():
    from virtualsink.uptraining.native import NativeLM, set_window
    from virtualsink.uptraining.qwen import disable_sinks, parameter_groups
    from virtualsink.uptraining.frozen_window_sinks import capture_prefix
    from virtualsink.uptraining.frozen_prefix import install_frozen_prefix
    torch.manual_seed(51)
    model = NativeLM(dict(model_type='qwen2', hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        hidden_act='silu', vocab_size=31, rms_norm_eps=1e-5, rope_theta=10000.,
        tie_word_embeddings=True), chunk_size=3)
    set_window(model,9); disable_sinks(model)
    pairs = capture_prefix(model.eval(),torch.tensor([2,3,5,7]))
    install_frozen_prefix(model,pairs,9)
    parameter_groups(model,'attention')
    state = {n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
    return model, state, parameter_groups


def test_gate_intervention_preserves_weights_and_prefix(diagnostic):
    from virtualsink.attention.temporal_ppr import RouterConfig
    from virtualsink.uptraining.temporal_ppr import install_temporal_ppr
    from virtualsink.uptraining.frozen_prefix import prefix_digest
    model,state,groups = model_and_adapter()
    diagnostic.load_adapter(model,state,groups)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    parameters_before = diagnostic.parameter_digest(model); prefix_before=prefix_digest(model)
    cfg=RouterConfig(block_size=2,window=5,remote_blocks=2,steps=3)
    ids=torch.randint(0,31,(1,29))
    with torch.no_grad():
        install_temporal_ppr(model,cfg); original=model.model(ids).last_hidden_state
        install_temporal_ppr(model,replace(cfg,gate='none')); changed=model.model(ids).last_hidden_state
        repeated=model.model(ids).last_hidden_state
    assert not torch.equal(original,changed)
    assert torch.equal(changed,repeated)
    assert diagnostic.parameter_digest(model)==parameters_before
    assert prefix_digest(model)==prefix_before


@pytest.mark.parametrize('corruption',['missing','extra','shape','nonfinite'])
def test_adapter_rejects_wrong_state_before_loading(diagnostic,corruption):
    model,state,groups=model_and_adapter(); name=next(iter(state))
    if corruption=='missing': state.pop(name)
    elif corruption=='extra': state['wrong_tensor']=torch.zeros(1)
    elif corruption=='shape': state[name]=state[name].flatten()[:1]
    else: state[name].flatten()[0]=float('nan')
    before=diagnostic.parameter_digest(model)
    with pytest.raises(ValueError): diagnostic.load_adapter(model,state,groups)
    assert diagnostic.parameter_digest(model)==before


def test_original_score_reproduction_gate(diagnostic):
    score=dict(per_block_ce=[2.,4.],ce=3.,ppl=math.exp(3.))
    assert diagnostic.validate_scores(score,score)==0.
    previous=dict(per_block_ce=[2.00001,4.])
    with pytest.raises(ValueError,match='reproduction failed'):
        diagnostic.validate_scores(score,previous)
    score['ce']=2.
    with pytest.raises(ValueError,match='mean mismatch'): diagnostic.validate_scores(score)


def test_missing_case_never_reports_success(diagnostic,tmp_path,monkeypatch):
    plan=dict(cases=[dict(case=dict(id='missing'))])
    monkeypatch.setattr(diagnostic,'verify_experiment',lambda root:(plan,tmp_path/'source'))
    with pytest.raises(RuntimeError,match='1 missing'):
        diagnostic.report(tmp_path)
    assert json.loads((tmp_path/'INCOMPLETE.json').read_text())['complete'] is False
    assert not (tmp_path/'REPORT.json').exists()
