"""The scaling decision must reject missing, unstable, or worse pilot results."""
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location('alternating_runner',
    Path(__file__).resolve().parents[1] / 'hpc/run_alternating_windows.py')
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def fixture(root):
    (root / 'source-sha256.json').write_text('{}')
    for arm in RUNNER.PILOT_ARMS:
        folder = root / 'pilot' / (arm + '-1729')
        folder.mkdir(parents=True)
        stream = dict(ce=2., post_eviction_ce=2., beyond_ten_windows_ce=2., target_ids_sha256='same')
        (folder / 'initial.json').write_text(json.dumps(dict(ce=2.1, stream=stream)))
        (folder / 'complete.json').write_text(json.dumps(dict(steps=64,
            identity=dict(source_sha256=RUNNER.sha(root / 'source-sha256.json')),
            final=dict(ce=2., stream=stream), peak_allocated_bytes=123)))
        rows = [dict(step=i, ce=3.-i/128, gradient_norm=.5, step_seconds=1.) for i in range(1,65)]
        (folder / 'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))


def test_complete_near_equivalent_results_advance(tmp_path):
    fixture(tmp_path)
    RUNNER.decide(tmp_path)
    assert json.loads((tmp_path / 'pilot-decision.json').read_text())['advance']


@pytest.mark.parametrize('failure', ['quality', 'missing', 'nonfinite', 'targets', 'unstable'])
def test_unsafe_advancement_is_rejected(tmp_path, failure):
    fixture(tmp_path)
    folder = tmp_path / 'pilot/alternating-1729'
    if failure == 'missing':
        (folder / 'complete.json').unlink()
    elif failure in ['quality', 'targets']:
        path = folder / 'complete.json'; value = json.loads(path.read_text())
        if failure == 'quality':
            value['final']['stream']['beyond_ten_windows_ce'] += .04
        else:
            value['final']['stream']['target_ids_sha256'] = 'different'
        path.write_text(json.dumps(value))
    else:
        path = folder / 'metrics.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if failure == 'nonfinite':
            rows[-1]['gradient_norm'] = float('nan')
        else:
            for row in rows[-8:]:
                row['ce'] = 5.
        path.write_text('\n'.join(json.dumps(r) for r in rows))
    try:
        RUNNER.decide(tmp_path)
    except (AssertionError, FileNotFoundError):
        assert not (tmp_path / 'pilot-decision.json').exists()
    else:
        assert not json.loads((tmp_path / 'pilot-decision.json').read_text())['advance']
