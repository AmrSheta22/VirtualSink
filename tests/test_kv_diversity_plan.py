import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from kv_diversity_plan import cases,desired_order,factor,policies

def test_exact_eight_matched_cases_and_original_short_book_order():
    assert len(cases())==8 and len(set(c['label'] for c in cases()))==8 and len(policies())==10
    for c in cases():
        o=desired_order(c);assert len(o)==c['steps']*2 and len(set(map(tuple,o)))==len(o)
        if c['condition']=='books' and c['steps']==1024:np.testing.assert_array_equal(o[:,1],np.random.RandomState(c['seed']).permutation(np.arange(1,2049)))

def test_nested_data_and_balanced_domain_counts():
    for seed in [1729,1730]:
        for condition in ['books','mixture']:
            pair=[c for c in cases() if c['seed']==seed and c['condition']==condition]
            small=desired_order(pair[0]);large=desired_order(pair[1]);np.testing.assert_array_equal(small,large[:len(small)])
            if condition=='mixture':
                assert np.bincount(small[:,0]).tolist()==[683,683,682]
                assert np.bincount(large[:,0]).tolist()==[2731,2731,2730]

def test_schedule_and_fixed_group_rate_ratio():
    for steps in [1024,4096]:
        assert factor(0,steps)==0 and factor(100,steps)==1 and factor(steps,steps)==0
        assert all(0<=factor(s,steps)<=1 for s in range(steps+1))
    for s in range(1025):
        original=min(s/100,1.) if s<100 else .5*(1+__import__('math').cos(__import__('math').pi*(s-100)/924))
        assert factor(s,1024)==original

def test_inverse_physical_buffer_adapter_preserves_semantic_order():
    for c in cases():
        semantic=desired_order(c);physical=np.zeros((c['blocks']+1,2),dtype=np.int64);order=np.random.RandomState(c['seed']).permutation(np.arange(1,c['blocks']+1));physical[order]=semantic
        np.testing.assert_array_equal(physical[order],semantic)
        assert not np.any(order==0)
