import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from virtualsink.uptraining.mean_evicted_kv import EvictedKeyMean


def test_cumulative_mean_counts_every_evicted_key_and_handles_chunks():
    keys = torch.arange(2*17*8, dtype=torch.float32).reshape(1, 2, 17, 8)
    state = EvictedKeyMean()
    for a, b in [(0, 3), (3, 4), (4, 11), (11, 17)]:
        state.add(keys[:, :, a:b])
        assert state.count == b
        torch.testing.assert_close(state.mean(keys.dtype), keys[:, :, :b].double().mean(2).float(), rtol=0, atol=0)
