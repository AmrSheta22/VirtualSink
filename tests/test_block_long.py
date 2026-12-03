"""Matched controls, warmup transfer, two trajectories and exact long-run resume."""
import copy

import pytest
import torch

from test_block_initialization import tiny
from test_block_memory import state_close
from test_recurrent_training import corpus
from virtualsink.uptraining.block_long import (
    COMMON, backbone_digest, flags_for, make_optimizer, pack_state, save,
    set_rates, train_pair, unpack_state,
)
from virtualsink.uptraining.train_recurrent import load_checkpoint

CFG = dict(COMMON, steps=8, memory_warmup=1, lr_warmup=2, segment=3,
           unroll_segments=2, loss_chunk=2)


@pytest.mark.parametrize('arm', ['block', 'null', 'fifo'])
@pytest.mark.parametrize('adapting', [False, True])
def test_exact_next_update_after_checkpoint(tmp_path, arm, adapting):
    data, _ = corpus(tmp_path)
    model = tiny()
    model.checkpointing = True
    optimizer = make_optimizer(model, arm, adapting, cfg=CFG)
    set_rates(optimizer, 0, CFG)
    with torch.set_grad_enabled(optimizer is not None):
        losses, count, states, cursor = train_pair(model, data, (0, 0), (None, None), arm, 'cpu',
                                                  CFG, perform_backward=optimizer is not None)
    if optimizer is not None:
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
    assert losses[0] == losses[1] and count == 6 and cursor == (0, 6)
    state_close(states[0], states[1])
    path = tmp_path / 'last.pt'
    save(path, model, optimizer, 1, cursor, states, count, adapting, {'test': arm}, 4., 'digest')
    saved = load_checkpoint(path)
    other = copy.deepcopy(model)
    other.load_state_dict(saved['model'])
    restored_opt = make_optimizer(other, arm, adapting, cfg=CFG)
    if restored_opt is not None:
        restored_opt.load_state_dict(saved['optimizer'])
    restored_states = tuple(unpack_state(s, 'cpu') for s in saved['states'])
    actual = []
    for current, opt, carried in ((model, optimizer, states), (other, restored_opt, restored_states)):
        set_rates(opt, 1, CFG)
        if opt is not None:
            opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(opt is not None):
            result = train_pair(current, data, cursor, carried, arm, 'cpu', CFG,
                                perform_backward=opt is not None)
        if opt is not None:
            opt.step()
        actual.append(result)
    assert actual[0][:2] == actual[1][:2] and actual[0][3] == actual[1][3]
    for a, b in zip(actual[0][2], actual[1][2]):
        state_close(a, b)
    for (name, p), (_, q) in zip(model.named_parameters(), other.named_parameters()):
        torch.testing.assert_close(p, q, atol=1e-7, rtol=1e-6, msg=name)


@pytest.mark.parametrize('arm', ['block', 'null', 'fifo'])
def test_frozen_warmup_then_backbone_update_with_preserved_moments(tmp_path, arm):
    model = tiny()
    data, _ = corpus(tmp_path)
    digest = backbone_digest(model)
    optimizer = make_optimizer(model, arm, False, cfg=CFG)
    with torch.set_grad_enabled(optimizer is not None):
        _, _, states, cursor = train_pair(model, data, (0, 0), (None, None), arm, 'cpu', CFG,
                                          perform_backward=optimizer is not None)
    if optimizer is not None:
        optimizer.step()
    assert backbone_digest(model) == digest
    if optimizer is not None:
        parameter = next(p for group in optimizer.param_groups for p in group['params'])
        moment = optimizer.state[parameter]['exp_avg'].clone()
    updated = make_optimizer(model, arm, True, optimizer, CFG)
    if optimizer is not None:
        torch.testing.assert_close(updated.state[parameter]['exp_avg'], moment)
    owned = {id(p) for group in updated.param_groups for p in group['params']}
    assert owned == {id(p) for p in model.parameters() if p.requires_grad}
    updated.zero_grad(set_to_none=True)
    train_pair(model, data, cursor, states, arm, 'cpu', CFG)
    assert model.base.model.layers[0].self_attn.q_proj.weight.grad.abs().sum() > 0
    for name, p in model.memory.named_parameters():
        expected = arm == 'block' or (arm == 'null' and name.endswith(('null_weight', 'null_bias')))
        assert p.requires_grad == expected
        if not expected:
            assert p.grad is None
    updated.step()
    assert backbone_digest(model) != digest


def test_state_packing_and_flags_reject_invalid_arm():
    model = tiny()
    state = model(torch.tensor([[1, 2, 3, 4, 5, 6]])).state.detach()
    state_close(state, unpack_state(pack_state(state), 'cpu'))
    assert pack_state(None) is None and unpack_state(None, 'cpu') is None
    with pytest.raises(ValueError):
        flags_for('teacher')


def test_full_article_bands_include_tails_without_overlap():
    from hpc.eval_block_long import regions
    losses = torch.arange(300, dtype=torch.float64)
    result = regions(losses, 4000)
    assert result['all']['tokens'] == 300
    assert result['0-4K']['tokens'] == 96
    assert result['4-8K']['tokens'] == 204
    assert sum(result[name]['loss_sum'] for name in ('0-4K', '4-8K', '8-12K', '12-16K')) == losses.sum().item()
    assert result['12-16K']['tokens'] == 0
