import pytest
import torch
from virtualsink.uptraining.native import NativeLM
from virtualsink.uptraining.alternating_windows import configure
from virtualsink.uptraining.frozen_window_sinks import capture_prefix, FrozenSinkDecoder, PhysicalPrefixOracle


def model():
    torch.manual_seed(51)
    m = NativeLM(dict(model_type='llama', hidden_size=16, intermediate_size=32,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        hidden_act='silu', vocab_size=31, rms_norm_eps=1e-5,
        rope_theta=100000., tie_word_embeddings=True), chunk_size=3).eval()
    configure(m, 'alternating', 8, 13)
    return m


@pytest.mark.parametrize('chunk', [1, 3, 17])
def test_frozen_prefix_matches_physical_oracle_across_eviction(chunk):
    m = model(); prefix = torch.tensor([2, 3, 5, 7]); ids = torch.randint(0, 31, (73,))
    pairs = capture_prefix(m, prefix); oracle = PhysicalPrefixOracle(m)
    for token in prefix:
        oracle.hidden(token)
    for physical, virtual in zip(oracle.cache, pairs):
        for a, b in zip(physical, virtual):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    expected = torch.cat([oracle.hidden(token) for token in ids])
    decoder = FrozenSinkDecoder(m, pairs)
    actual = torch.cat([decoder.hidden(ids[i:i+chunk]) for i in range(0,len(ids),chunk)])
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=2e-5)
    for pair, capacity in zip(decoder.cache, decoder.windows):
        assert pair[0].shape[2] + 4 <= capacity - 1
    assert decoder.usage().shape == (4, 4, 4)
    assert (decoder.usage().sum(-1) <= 1).all()
    for source, held in zip(pairs, decoder.prefix):
        for a, b in zip(source, held):
            assert torch.equal(a, b) and not b.requires_grad


def test_zero_values_preserves_keys_and_causality():
    m=model();pairs=capture_prefix(m,torch.tensor([2,3,5,7]))
    a=torch.randint(0,31,(37,));b=a.clone();b[16:]=(b[16:]+1)%31
    normal=FrozenSinkDecoder(m,pairs);zero=FrozenSinkDecoder(m,pairs,zero_values=True)
    for source,held in zip(normal.prefix,zero.prefix):
        assert torch.equal(source[0],held[0]) and torch.count_nonzero(held[1])==0
    out1=normal.hidden(a);out2=FrozenSinkDecoder(m,pairs).hidden(b)
    torch.testing.assert_close(out1[:16],out2[:16])
    assert not torch.allclose(out1,zero.hidden(a))
