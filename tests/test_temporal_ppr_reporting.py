"""A failed/missing worker must never produce a successful experiment report."""
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def runner():
    path = Path(__file__).resolve().parents[1]/'hpc/run_temporal_ppr.py'
    spec = importlib.util.spec_from_file_location('ppr_runner_reporting_test', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_missing_trial_is_recorded_and_raises(tmp_path, monkeypatch, runner):
    plan = dict(cases=[dict(id='missing')], scope='test')
    monkeypatch.setattr(runner, 'verify', lambda root: plan)
    with pytest.raises(RuntimeError, match='1 missing'):
        runner.report(tmp_path, 'reference')
    result = json.loads((tmp_path/'INCOMPLETE.json').read_text())
    assert result['complete'] is False and result['missing']==['missing']
    assert not (tmp_path/'REPORT.json').exists()


def complete_case(tmp_path, runner):
    case = dict(id='baseline', method='frozen_budget_swa', seed=1729)
    plan = dict(cases=[case], methods=['frozen_budget_swa'], steps=2, scope='test')
    for name in ['source-sha256.json', 'plan.json', 'assets-sha256.json', 'frozen-prefix.pt']:
        (tmp_path/name).write_bytes(b'pinned fixture')
    identity = dict(case=case, backend='reference', seed=1729, prefix_tensor_sha256='tensor-digest')
    for field, name in [('source_sha256','source-sha256.json'),('plan_sha256','plan.json'),
                        ('assets_sha256','assets-sha256.json'),('prefix_file_sha256','frozen-prefix.pt')]:
        identity[field] = runner.sha256(tmp_path/name)
    folder = tmp_path/'results/baseline/attempt-1'; folder.mkdir(parents=True)
    (folder/'adapter.pt').write_bytes(b'adapter fixture')
    (folder/'metrics.jsonl').write_text('{"step":1}\n{"step":2}\n')
    (folder/'config.json').write_text(json.dumps(identity))
    row = dict(identity=identity, steps=2, final_prefix_sha256='tensor-digest', median_step_seconds=1.)
    for name in ['initial_validation', 'final_validation', 'test']:
        row[name] = dict(per_block_ce=[2.,4.], ce=3.)
    for field, name in [('adapter_sha256','adapter.pt'),('metrics_sha256','metrics.jsonl'),('config_sha256','config.json')]:
        row[field] = runner.sha256(folder/name)
    runner.write(folder/'complete.json', row)
    return plan, folder


def test_complete_report_recomputes_paired_arithmetic(tmp_path, monkeypatch, runner):
    plan, _ = complete_case(tmp_path, runner)
    monkeypatch.setattr(runner, 'verify', lambda root: plan)
    runner.report(tmp_path, 'reference')
    result = json.loads((tmp_path/'REPORT.json').read_text())
    assert result['complete']
    assert result['metrics']['frozen_budget_swa']['mean_paired_ce']==0.


def test_changed_metrics_cannot_pass_report(tmp_path, monkeypatch, runner):
    plan, folder = complete_case(tmp_path, runner)
    monkeypatch.setattr(runner, 'verify', lambda root: plan)
    (folder/'metrics.jsonl').write_text('{"step":1}\n')
    with pytest.raises(ValueError, match='hash mismatch'):
        runner.report(tmp_path, 'reference')
    assert not (tmp_path/'REPORT.json').exists()
