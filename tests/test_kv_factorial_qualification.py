import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from kv_factorial_qualification import classify


def test_failed_mixed_gate_stays_failed_even_with_exact_repeatable_streaming():
    x=classify(0,.00545977,.000259669,.00104475,True,True)
    assert not x['original_mixed_gate_passed'] and x['streaming_diagnostic_allowed']
    assert x['qualification'].startswith('FAILED_')


def test_absolute_gate_boundary_is_strict_and_not_hidden_by_small_ce():
    x=classify(0,.01,.0001,.0005,True,True)
    assert not x['original_mixed_gate_passed']


def test_failed_gate_without_independent_repeat_evidence_cannot_enter_diagnostic():
    assert not classify(0,.0113,.0002,.0007)['streaming_diagnostic_allowed']
    assert not classify(.00001,.0113,.0002,.0007,True,True)['streaming_diagnostic_allowed']


def test_original_pass_is_preserved():
    x=classify(0,.006,.0002,.0008)
    assert x['original_mixed_gate_passed'] and x['streaming_diagnostic_allowed']
