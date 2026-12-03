import importlib.util
from pathlib import Path


def test_retention_controls_have_identical_logical_kv_through_wraparound():
    path=Path(__file__).resolve().parents[1]/'hpc/benchmark_sink_fragmentation.py'
    spec=importlib.util.spec_from_file_location('fragmentation_benchmark',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.layout_gate('cpu')['cache_retention_exact']
