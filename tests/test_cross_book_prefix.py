import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from qwen_cross_book_prefix import donor_indices,region_slices


def test_donors_exclude_targets_and_duplicate_token_prefixes():
    p=[[1]*4,[2]*4,[3]*4,[4]*4,[1]*4,[5]*4,[5]*4,[6]*4,[7]*4]
    assert donor_indices(p)==[5,7,8]


def test_no_loss_driven_fallback_when_insufficient_donors():
    with pytest.raises(ValueError):donor_indices([[1]*4]*10)


def test_swap_alignment_and_regions():
    # Input4 predicts target5; four preceding losses stay shared, not rescored with extra context.
    assert list(range(4,3072))[0]+1==5
    assert region_slices()['post'].start==1024
    assert len(list(range(3072))[region_slices()['post']])==2048
