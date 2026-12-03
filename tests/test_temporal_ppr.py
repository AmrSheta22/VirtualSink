"""Independent diffusion, mask, derivative, causality, and frozen-KV oracles."""
from dataclasses import replace

import pytest
import torch

from virtualsink.attention.temporal_ppr import (
    RouterConfig, topology, transition, diffuse, route, block_layout, reference_attention,
)


def dense_transition(ids, weights):
    m = weights.shape[-2]
    result = weights.new_zeros(*weights.shape[:-1], m)
    return result.scatter_add(-1, ids.expand_as(weights), weights)


def test_directed_transition_and_diffusion_match_dense_and_fixed_point():
    torch.manual_seed(8)
    cfg = RouterConfig(block_size=2, window=3, steps=7)
    q, k = [torch.randn(2, 2, 9, 4, dtype=torch.float64, requires_grad=True) for _ in range(2)]
    ids, weights = transition(q, k, cfg)
    p = dense_transition(ids, weights)
    torch.testing.assert_close(p.sum(-1), torch.ones_like(p[..., 0]))
    assert torch.count_nonzero(p.triu(1)) == 0
    assert p[..., 0, 0].eq(1).all()
    seeds = torch.tensor([4, 8])
    actual = diffuse(ids, weights, seeds, cfg.steps, cfg.alpha)
    seed = torch.nn.functional.one_hot(seeds, 9).double().expand(2, 2, -1, -1)
    expected = seed
    for _ in range(cfg.steps):
        expected = (1-cfg.alpha)*(expected @ p)+cfg.alpha*seed
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.sum(-1), torch.ones_like(actual[..., 0]))
    inverse = torch.linalg.inv(torch.eye(9, dtype=p.dtype)-(1-cfg.alpha)*p)
    converged = diffuse(ids, weights, seeds, 200, cfg.alpha)
    torch.testing.assert_close(converged, cfg.alpha*(seed@inverse), atol=1e-12, rtol=1e-12)
    a = torch.autograd.grad(actual.square().sum(), (q, k), retain_graph=True)
    b = torch.autograd.grad(expected.square().sum(), (q, k))
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y)
        assert torch.isfinite(x).all() and x.abs().sum() > 0


def test_dyadic_edge_escapes_local_hop_wall_and_no_zero_score_fabrication():
    cfg = RouterConfig(block_size=2, window=2, steps=1, semantic_mix=0, remote_blocks=4)
    x = torch.zeros(1, 1, 17, 4)
    ids, p = transition(x, x, cfg)
    pi = diffuse(ids, p, torch.tensor([16]), 1, cfg.alpha)
    assert pi[0, 0, 0, 0] > 0  # direct distance-16 shortcut in ONE hop
    selected, gates, _ = route(x, x, cfg)
    assert selected[..., :2, :].eq(-1).all()
    assert torch.isfinite(gates).all()
    assert (selected[0, 0, 16] == 0).any()
    for i in range(17):
        valid = selected[0, 0, i] >= 0
        assert (selected[0, 0, i, valid] < i-1).all()


def test_historical_edges_are_causal_and_union_keeps_mass():
    edges = torch.full((8, 2), -1)
    edges[7] = torch.tensor([1, 2])
    ids, prior = topology(8, 2, 'cpu', edges)
    assert 1 in ids[7].tolist()
    torch.testing.assert_close(prior.sum(-1), torch.ones(8))
    edges[3, 0] = 4
    with pytest.raises(ValueError, match='backward'):
        topology(8, 2, 'cpu', edges)


@pytest.mark.parametrize('gate', ['normalized', 'raw', 'none'])
def test_gate_normalization_is_over_all_eligible_blocks(gate):
    cfg = RouterConfig(block_size=2, window=2, steps=8, remote_blocks=2, gate=gate)
    torch.manual_seed(42)
    q, k = [torch.randn(1, 1, 10, 4, dtype=torch.float64) for _ in range(2)]
    chosen, gates, _ = route(q, k, cfg)
    ids, weights = transition(q, k, cfg)
    pi = diffuse(ids, weights, torch.tensor([9]), cfg.steps, cfg.alpha)[0, 0, 0, :8]
    expected = pi.log()
    if gate == 'normalized': expected = expected - expected.logsumexp(-1)
    if gate == 'none': expected = torch.zeros_like(expected)
    torch.testing.assert_close(gates[0, 0, 9], expected[chosen[0, 0, 9]])


def dense_attention(q, k, v, blocks, bias, local, cfg, sl, sv):
    b, h, n, d = q.shape
    qp, kp = torch.arange(n)[:, None], torch.arange(n)[None, :]
    allowed = (kp <= qp)&(kp > qp-cfg.window)
    allowed = allowed[None, None].expand(b, h, -1, -1).clone()
    bias_matrix = q.new_zeros(b, h, n, n)
    for batch in range(b):
        for head in range(h):
            for row in range(blocks.shape[-2]):
                left, right = row*cfg.block_size, min((row+1)*cfg.block_size, n)
                for slot in range(local, blocks.shape[-1]):
                    block = blocks[batch, head, row, slot].item()
                    if block < 0: continue
                    ks, ke = block*cfg.block_size, min((block+1)*cfg.block_size, n)
                    allowed[batch, head, left:right, ks:ke] = True
                    bias_matrix[batch, head, left:right, ks:ke] = bias[batch, head, row, slot]
    logits = ((q@k.transpose(-1, -2))/d**.5+bias_matrix).masked_fill(~allowed, -torch.inf)
    weights = torch.cat((logits, sl), -1).softmax(-1)
    return weights[..., :n]@v+weights[..., n:]@sv, weights[..., :n].sum(-1)


@pytest.mark.parametrize('length,window', [(19, 3), (20, 4), (7, 1)])
def test_gathered_attention_and_all_gradients_match_independent_dense(length, window):
    torch.manual_seed(3)
    cfg = RouterConfig(block_size=2, window=window, remote_blocks=2)
    q, k, v = [torch.randn(2, 2, length, 4, dtype=torch.float64, requires_grad=True) for _ in range(3)]
    x = torch.randn(2, 2, (length+1)//2, 4, dtype=torch.float64)
    remote, gates, _ = route(x, x, cfg)
    gates = gates.detach().requires_grad_()
    blocks, bias, local = block_layout(remote, gates, length, cfg)
    sl = torch.randn(2, 2, length, 4, dtype=torch.float64, requires_grad=True)
    sv = torch.randn(2, 4, 4, dtype=torch.float64)
    out, mass = reference_attention(q, k, v, blocks, bias, local, cfg, sl, sv)
    expected, expected_mass = dense_attention(q, k, v, blocks, bias, local, cfg, sl, sv)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(mass, expected_mass)
    inputs = q, k, v, gates, sl
    actual_grad = torch.autograd.grad(out.square().sum(), inputs, retain_graph=True)
    expected_grad = torch.autograd.grad(expected.square().sum(), inputs)
    for a, b in zip(actual_grad, expected_grad): torch.testing.assert_close(a, b)


def tiny_model():
    from virtualsink.uptraining.native import NativeLM, set_window
    from virtualsink.uptraining.qwen import disable_sinks
    from virtualsink.uptraining.frozen_window_sinks import capture_prefix
    from virtualsink.uptraining.frozen_prefix import install_frozen_prefix
    torch.manual_seed(51)
    model = NativeLM(dict(model_type='qwen2', hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        hidden_act='silu', vocab_size=31, rms_norm_eps=1e-5, rope_theta=10000.,
        tie_word_embeddings=True), chunk_size=3)
    set_window(model, 9); disable_sinks(model)
    pairs = capture_prefix(model.eval(), torch.tensor([2, 3, 5, 7]))
    install_frozen_prefix(model, pairs, 9)
    return model


def test_native_swa_parity_intra_block_causality_and_frozen_optimizer():
    from virtualsink.uptraining.temporal_ppr import install_temporal_ppr
    from virtualsink.uptraining.frozen_prefix import prefix_digest
    from virtualsink.uptraining.qwen import parameter_groups
    model = tiny_model()
    ids = torch.randint(0, 31, (1, 29))
    before = prefix_digest(model)
    expected = model.model(ids).last_hidden_state
    cfg = RouterConfig(block_size=2, window=5, remote_blocks=2, steps=3)
    install_temporal_ppr(model, replace(cfg, method='swa'))
    torch.testing.assert_close(model.model(ids).last_hidden_state, expected, atol=3e-6, rtol=2e-5)
    install_temporal_ppr(model, cfg)
    original = model.model(ids).last_hidden_state
    changed = ids.clone(); changed[:, 15:] = (changed[:, 15:]+1)%31
    torch.testing.assert_close(model.model(changed).last_hidden_state[:, :15], original[:, :15])
    groups = parameter_groups(model, 'attention')
    opt = torch.optim.AdamW(groups)
    model.gradient_checkpointing_enable(); model.train()
    model.model(ids).last_hidden_state.square().mean().backward()
    for layer in model.model.layers:
        for p in (layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight,
                  layer.self_attn.v_proj.weight, layer.self_attn.o_proj.weight):
            assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        assert layer.self_attn.frozen_sink_keys.grad is None
    opt.step()
    assert prefix_digest(model) == before


@pytest.mark.parametrize('settings', [dict(alpha=0), dict(temperature=0), dict(steps=True),
    dict(remote_blocks=-1), dict(semantic_mix=2), dict(age_decay=-1)])
def test_invalid_config(settings):
    with pytest.raises(ValueError): RouterConfig(**settings)


def test_legacy_gather_backward_matches_duplicate_index_sum():
    from virtualsink.attention.temporal_ppr import _LegacyDeterministicGather
    torch.manual_seed(14)
    value = torch.randn(2, 3, 11, 4, dtype=torch.float64, requires_grad=True)
    index = torch.randint(0, 11, (2, 3, 13))  # includes padded/clamped duplicates
    actual = _LegacyDeterministicGather.apply(value, index)
    expected = torch.gather(value, 2, index[..., None].expand(-1, -1, -1, 4))
    do = torch.randn_like(actual)
    torch.testing.assert_close(actual, expected)
    a, = torch.autograd.grad(actual, value, do)
    b, = torch.autograd.grad(expected, value, do)
    torch.testing.assert_close(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='SM80+ Slurm gate required')
@pytest.mark.parametrize('length,window', [(95, 33), (96, 64), (255, 33)])
def test_triton_forward_and_backward_match_reference(length, window):
    if torch.cuda.get_device_capability()[0] < 8: pytest.skip('requires SM80+')
    from virtualsink.attention.temporal_ppr_triton import flash_attention
    torch.manual_seed(5)
    cfg = RouterConfig(block_size=32, window=window, remote_blocks=2)
    q, k, v = [torch.randn(2, 2, length, 32, device='cuda', requires_grad=True) for _ in range(3)]
    # Longer explicit remote coverage, including -1 padded rows.
    x = torch.randn(2, 2, (length+31)//32, 32, device='cuda')
    remote, gates, _ = route(x, x, cfg)
    gates = gates.detach().requires_grad_()
    blocks, bias, local = block_layout(remote, gates, length, cfg)
    sl = torch.randn(2, 2, length, 4, device='cuda', requires_grad=True)
    sv = torch.randn(2, 4, 32, device='cuda')
    expected, em = reference_attention(q, k, v, blocks, bias, local, cfg, sl, sv)
    actual, mass = flash_attention(q, k, v, blocks, bias, local, cfg, sl, sv)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(mass, em, atol=2e-6, rtol=2e-5)
    do = torch.randn_like(actual)
    inputs = q, k, v, gates, sl
    a = torch.autograd.grad(actual, inputs, do, retain_graph=True)
    b = torch.autograd.grad(expected, inputs, do)
    for aa, bb in zip(a, b):
        torch.testing.assert_close(aa, bb, atol=3e-5, rtol=3e-4)
