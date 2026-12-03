"""Independent dense-mask, causal, gradient and repeated-eviction checks."""
import pytest
import torch
from virtualsink.uptraining.native import NativeLM
from virtualsink.uptraining.alternating_windows import configure, windows, WindowDecoder


def tiny():
    torch.manual_seed(41)
    return NativeLM(dict(model_type='llama', hidden_size=16, intermediate_size=32,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        hidden_act='silu', vocab_size=31, rms_norm_eps=1e-5,
        rope_theta=100000., tie_word_embeddings=True), chunk_size=3)


def dense_reference(model, ids):
    # Independent attention arithmetic, including a separate RoPE construction.
    import torch.nn.functional as F
    x = model.model.embed_tokens(ids)
    n = ids.shape[1]
    for layer in model.model.layers:
        a = layer.self_attn
        z = layer.input_layernorm(x)
        q, k, v = [p(z).view(1, n, -1, a.head_dim).transpose(1, 2)
                   for p in (a.q_proj, a.k_proj, a.v_proj)]
        freq = a.rope_theta ** (-torch.arange(0, a.head_dim, 2).float() / a.head_dim)
        angles = torch.outer(torch.arange(n).float(), freq).repeat(1, 2)[None, None]
        def rope(t):
            left, right = t.chunk(2, -1)
            return t * angles.cos() + torch.cat((-right, left), -1) * angles.sin()
        q, k = rope(q), rope(k).repeat_interleave(a.heads // a.kv_heads, 1)
        v = v.repeat_interleave(a.heads // a.kv_heads, 1)
        p = torch.arange(n)
        mask = p[None] <= p[:, None]
        if a.window_size is not None:
            mask &= p[None] > p[:, None] - a.window_size
        out = ((q @ k.transpose(-1, -2)) / a.head_dim ** .5).masked_fill(~mask, -torch.inf).softmax(-1) @ v
        x = x + a.o_proj(out.transpose(1, 2).reshape(1, n, -1))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return model.model.norm(x)


@pytest.mark.parametrize('arm', ['alternating', 'wide', 'local', 'full'])
def test_dense_oracle_and_gradients(arm):
    model = tiny()
    configure(model, arm, 3, 7)
    ids = torch.randint(0, 31, (1, 25))
    actual = model.model(ids).last_hidden_state
    expected = dense_reference(model, ids)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    actual.square().mean().backward()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name


@pytest.mark.parametrize('arm', ['alternating', 'wide', 'local'])
@pytest.mark.parametrize('chunk', [1, 4, 11])
def test_cached_matches_dense_across_repeated_eviction(arm, chunk):
    model = tiny().eval()
    configure(model, arm, 3, 7)
    ids = torch.randint(0, 31, (47,))
    with torch.no_grad():
        expected = dense_reference(model, ids[None])[0]
        decoder = WindowDecoder(model)
        actual = torch.cat([decoder.hidden(ids[i:i+chunk]) for i in range(0, len(ids), chunk)])
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=2e-5)
    assert decoder.position == len(ids)
    for pair, w in zip(decoder.cache, decoder.windows):
        assert pair[0].shape[2] <= w - 1


def test_causality_and_schedule():
    assert windows('alternating', 4) == [512, 2048, 512, 2048]
    model = tiny().eval()
    configure(model, 'alternating', 3, 7)
    a = torch.randint(0, 31, (1, 23)); b = a.clone(); b[:, 13:] = (b[:, 13:] + 1) % 31
    with torch.no_grad():
        torch.testing.assert_close(model.model(a).last_hidden_state[:, :13],
                                   model.model(b).last_hidden_state[:, :13])
