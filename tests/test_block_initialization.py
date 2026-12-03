"""The stronger-read sweep must change only role bias and preserve the trajectory."""
import copy

import pytest
import torch

from hpc.run_block_memory import configure_memory_initialization, evaluate, initialization_probe, state_norms
from virtualsink.uptraining.block_memory import BlockMemoryLM
from virtualsink.uptraining.native import NativeLM


def tiny():
    torch.manual_seed(1729)
    config = dict(model_type='qwen2', vocab_size=23, hidden_size=16, intermediate_size=24,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        hidden_act='silu', rope_theta=10000., rms_norm_eps=1e-6, tie_word_embeddings=True)
    return BlockMemoryLM(NativeLM(config, 4), capacity=3)


@pytest.mark.parametrize('bias', [-4., -2.])
def test_only_role_bias_changes_without_rng_consumption(bias):
    model = tiny()
    before = copy.deepcopy(model.state_dict())
    rng = torch.get_rng_state().clone()
    configure_memory_initialization(model, bias)
    assert torch.equal(rng, torch.get_rng_state())
    for name, value in model.state_dict().items():
        if name.endswith('.role_bias'):
            assert (value == bias).all()
        elif isinstance(value, torch.Tensor):
            assert torch.equal(value, before[name]), name
    assert all((bank.null_bias == -8.).all() for bank in model.memory)


def test_rejects_unapproved_initialization():
    with pytest.raises(ValueError, match='only -4 and -2'):
        configure_memory_initialization(tiny(), -8.)


def test_bias_change_matches_softmax_odds_on_same_keys():
    model = tiny()
    bank = model.memory[0]
    logits = torch.randn(1, 4, 9)
    physical_null_partition = torch.randn(1, 4, 1)
    odds = []
    for bias in (-4., -2.):
        configure_memory_initialization(model, bias)
        scores = logits + bank.role_bias.repeat(1, 3)[None]
        odds.append((scores.logsumexp(-1, keepdim=True) - physical_null_partition).exp())
    torch.testing.assert_close(odds[1] / odds[0], torch.full_like(odds[0], torch.exp(torch.tensor(2.)).item()))


def test_initial_probe_preserves_rng_parameters_training_and_streaming(monkeypatch):
    monkeypatch.setattr(torch.Tensor, 'cuda', lambda self: self)
    model = tiny()
    configure_memory_initialization(model, -2.)
    before = copy.deepcopy(model.state_dict())
    rng = torch.get_rng_state().clone()

    class Data:
        def length(self, index):
            return 16

        def segment(self, index, start, count):
            ids = torch.arange(start, min(start + count + 1, 16))[None] % 23
            return ids[:, :-1], ids[:, 1:]

    report = initialization_probe(model, Data(), tokens=15)
    assert model.training
    assert report['tokens'] == 15 and report['post_publication_tokens'] == 10
    assert torch.equal(rng, torch.get_rng_state())
    for name, value in model.state_dict().items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, before[name]), name
    with torch.no_grad():
        output = model(torch.arange(15)[None] % 23, diagnostics=True)
    torch.testing.assert_close(torch.tensor(report['mean_role_mass_by_layer_head']),
                               output.diagnostics.mean((1, 3)))
    torch.testing.assert_close(torch.tensor(report['post_publication_role_mass_by_layer_head']),
                               output.diagnostics[:, :, :, 5:].mean((1, 3)))
    norms = state_norms(model, output.state)
    assert len(norms) == 2
    for layer, saved in zip(norms, output.state.layers):
        expected = saved.memory_value.reshape(1, 4, -1, 3, 4).square().mean((0, 2, 4)).sqrt()
        torch.testing.assert_close(torch.tensor(layer['memory_value_rms']), expected)


def test_detailed_evaluation_preserves_scores_and_reports_head_means(monkeypatch):
    import io
    import json
    monkeypatch.setattr(torch.Tensor, 'cuda', lambda self: self)
    model = tiny()
    configure_memory_initialization(model, -4.)

    class Data:
        def length(self, index):
            return 16

        def segment(self, index, start, count):
            ids = torch.arange(start, min(start + count + 1, 16))[None] % 23
            return ids[:, :-1], ids[:, 1:]

    ordinary, detailed = io.StringIO(), io.StringIO()
    a = evaluate(model, Data(), [0], 'test', {}, ordinary)
    b = evaluate(model, Data(), [0], 'test', {}, detailed, detailed=True)
    assert a == b
    row = json.loads(detailed.getvalue())
    assert row['losses'] == json.loads(ordinary.getvalue())['losses']
    torch.testing.assert_close(torch.tensor(row['mean_role_mass_by_layer_head']).mean((0, 1)),
                               torch.tensor(row['mean_role_mass']))
    assert len(row['state_norms_by_layer']) == 2
