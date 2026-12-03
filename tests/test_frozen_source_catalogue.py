import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))


def test_frozen_source_catalogue_survives_pytest_cache_changes_but_detects_code_changes(tmp_path):
    from freeze_source_manifest import collect_sources
    source=tmp_path/'hpc';source.mkdir();(source/'experiment.py').write_text('original scientific code')
    cache=tmp_path/'.pytest_cache/v/cache';cache.mkdir(parents=True);(cache/'nodeids').write_text('before test run')
    bytecode=source/'__pycache__';bytecode.mkdir();(bytecode/'experiment.pyc').write_bytes(b'generated')
    frozen=collect_sources(tmp_path);assert set(frozen)=={'hpc/experiment.py'}
    (cache/'nodeids').write_text('after test run');assert collect_sources(tmp_path)==frozen
    (source/'experiment.py').write_text('modified scientific code');assert collect_sources(tmp_path)!=frozen
