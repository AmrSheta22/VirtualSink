import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from kv_storage_guard import require_space,StoragePressure

def test_shared_space_pressure_is_execution_blocker_not_divergence():
    with pytest.raises(StoragePressure):require_space('.',100,lambda _:SimpleNamespace(free=99))
    assert require_space('.',100,lambda _:SimpleNamespace(free=100))==100

def test_guard_does_not_call_scientific_loss_when_storage_is_full(monkeypatch,tmp_path):
    import kv_storage_guard as guard
    called=[];module=SimpleNamespace(legacy=SimpleNamespace(language_loss=lambda:called.append('loss')),torch=SimpleNamespace(save=lambda:called.append('save')))
    monkeypatch.setattr(guard,'require_space',lambda *args:3*1024**3)
    guard.install(tmp_path,module)
    monkeypatch.setattr(guard,'require_space',lambda *args:(_ for _ in ()).throw(StoragePressure('full')))
    with pytest.raises(StoragePressure):module.legacy.language_loss()
    with pytest.raises(StoragePressure):module.torch.save()
    assert called==[]
