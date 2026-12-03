import hashlib,json,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from kv_qualification_recovery import classify


def fixture_folder(tmp_path):
    (tmp_path/'final.pt').write_bytes(b'checkpoint')
    return hashlib.sha256(b'checkpoint').hexdigest()


def test_missing_summary_is_execution_failure_not_silent_skip(tmp_path):
    fixture_folder(tmp_path)
    with pytest.raises(FileNotFoundError):classify(tmp_path)


def test_pinned_scientific_failure_retains_flag_without_summary(tmp_path):
    h=fixture_folder(tmp_path)
    failure={'status':'failed','checkpoint_sha256':h,'error':'Tensor-likes are not close'}
    (tmp_path/'qualification-attempts').mkdir()
    (tmp_path/'qualification-attempts/failure.json').write_text(json.dumps(failure))
    outcome=classify(tmp_path,failure)
    assert outcome['qualified'] is False and outcome['status']=='FAILED_CACHED_ORACLE'
    assert not (tmp_path/'summary.json').exists()
    (tmp_path/'final.pt').write_bytes(b'changed')
    with pytest.raises(AssertionError):classify(tmp_path,failure)


def test_pass_requires_oracle_and_checkpoint_hash(tmp_path):
    h=fixture_folder(tmp_path)
    (tmp_path/'summary.json').write_text(json.dumps({'final_sha256':h}))
    (tmp_path/'oracle.json').write_text(json.dumps({'cached_oracle_passed':False}))
    with pytest.raises(AssertionError):classify(tmp_path)
    (tmp_path/'oracle.json').write_text(json.dumps({'cached_oracle_passed':True}))
    assert classify(tmp_path)['qualified'] is True


def test_regression_old_worker_fails_pinned_endpoint_new_classification_continues(tmp_path):
    h=fixture_folder(tmp_path)
    failure={'status':'failed','checkpoint_sha256':h,'error':'Tensor-likes are not close'}
    (tmp_path/'qualification-attempts').mkdir()
    (tmp_path/'qualification-attempts/failure.json').write_text(json.dumps(failure))
    # Reproduce the old unconditional summary read before testing the recovery.
    with pytest.raises(FileNotFoundError):(tmp_path/'summary.json').read_text()
    outcomes={'failed':classify(tmp_path,failure),'healthy':{'qualified':True}}
    eligible=[p for p,v in outcomes.items() if v['qualified']]
    assert eligible==['healthy'] and outcomes['failed']['qualified'] is False
