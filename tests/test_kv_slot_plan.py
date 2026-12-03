import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
import kv_slot_plan as plan


def test_budget_recipe_and_mixture_prefix():
    from kv_diversity_plan import desired_order
    for c in plan.cases():
        large={**c,'blocks':8192,'steps':4096}
        order=desired_order(large)[:plan.BLOCKS]
        assert np.bincount(order[:,0],minlength=3).tolist()==[1366,1365,1365]
        assert len(set(map(tuple,order.tolist())))==4096
        assert c['blocks']*2048==8388608 and c['steps']==2048
    assert plan.factor(0)==0 and plan.factor(100)==1 and plan.factor(2048)==0
    assert len(plan.policies())==10


def test_inverse_packing_preserves_semantic_sequence(tmp_path,monkeypatch):
    monkeypatch.setattr(plan,'BLOCK',4);monkeypatch.setattr(plan,'BLOCKS',12)
    pools=[np.arange(52,dtype='<i8')+100*d for d in range(3)]
    desired=np.array([(i%3,i//3+1) for i in range(12)])
    path=tmp_path/'train.bin';plan.pack(path,pools,desired,1729)
    out=np.memmap(path,dtype='<i8',mode='r').reshape(-1,4)
    actual=np.random.RandomState(1729).permutation(np.arange(1,13))
    for dst,(d,b) in zip(actual,desired):np.testing.assert_array_equal(out[dst],pools[d][4*b:4*(b+1)])
    np.testing.assert_array_equal(out[0],pools[0][:4])


def test_policy_roundtrip():
    assert plan.decode_policy('natural')==(4,None)
    for s in plan.SLOTS:
        assert plan.decode_policy(f'frozen{s}')==(s,None)
        for seed in plan.SEEDS:assert plan.decode_policy(f's{s}-{seed}')==(s,seed)
