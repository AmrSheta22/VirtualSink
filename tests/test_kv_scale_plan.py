import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from kv_scale_plan import *


def test_matched_scaled_cases_and_sealed_selection():
    cases=training_cases();assert len(cases)==len({c['label'] for c in cases})==18
    assert BLOCK*TRAIN_BLOCKS==4194304 and STEPS*2==TRAIN_BLOCKS
    for seed in SEEDS:assert len([c for c in cases if c['seed']==seed])==6
    assert choose_rate({1e-4:3.,3e-4:2.99,1e-3:3.01})==3e-4
    assert choose_rate({1e-4:3.,3e-4:2.9999999,1e-3:3.01})==1e-4
    assert choose_rate({1e-4:3.,1e-3:2.9})==1e-3  # a recorded-divergent rate is ineligible


def test_no_duplicate_confirmation_policies_when_base_wins():
    p=final_policies({'values':1e-4,'joint':1e-4});assert len(p)==len(set(p))==8
    p=final_policies({'values':3e-4,'joint':1e-3});assert len(p)==len(set(p))==14


def test_schedule_keeps_key_value_ratio_and_reaches_zero():
    assert schedule_factor(0)==0 and schedule_factor(WARMUP)==1 and schedule_factor(STEPS)==0
    assert schedule_factor(512)>schedule_factor(900)>0
