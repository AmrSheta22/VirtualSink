import hashlib,json,sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from verify_sink_timing import plan,report


def test_failed_numerical_gate_cannot_return_successful_report(tmp_path):
    zeros=np.zeros(3072,dtype='<f8');ones=np.ones(3072,dtype='<f8')
    np.save(tmp_path/'reference.npy',zeros);np.save(tmp_path/'bad_reference.npy',ones)
    pins={}
    for label in ['static_physical','static_virtual','packed_split']:
        path=tmp_path/('bad_reference.npy' if label=='static_physical' else 'reference.npy')
        pins[label]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    (tmp_path/'manifest.json').write_text(json.dumps({'input_ids_sha256':'test-ids','historical_outputs':pins}))
    for case in plan():
        folder=tmp_path/'results'/case['id'];folder.mkdir(parents=True)
        np.save(folder/'losses.npy',zeros)
        row={'case':case,'input_ids_sha256':'test-ids','losses_sha256':hashlib.sha256((folder/'losses.npy').read_bytes()).hexdigest(),
             'wall_tokens_per_second':1.,'cuda_stream_event_tokens_per_second':1.}
        (folder/'complete.json').write_text(json.dumps(row))
    with pytest.raises(SystemExit) as error:report(tmp_path)
    assert error.value.code!=0
    assert not json.loads((tmp_path/'statistics.json').read_text())['all_original_ce_gates_passed']
