import sys
from pathlib import Path
import pytest,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from weighted_prefix_initialization import weights_from_totals,collapse


def test_normalize_per_layer_head_and_use_same_weights_for_raw_kv():
    totals=torch.tensor([[[1.,2.,3.,4.],[4.,3.,2.,1.]]]);w=weights_from_totals(totals)
    torch.testing.assert_close(w.sum(-1),torch.ones((1,2),dtype=torch.float64))
    k=torch.arange(16.).reshape(2,4,2);v=k+10
    out=collapse([{'key':k,'value':v}],w)[0]
    torch.testing.assert_close(out['key'],(k.double()*w[0,:,:,None]).sum(1,keepdim=True).float())
    torch.testing.assert_close(out['value']-out['key'],torch.full((2,1,2),10.))


def test_one_hot_recovers_selected_token():
    x=torch.randn(2,4,3);w=weights_from_totals(torch.tensor([[[0.,0.,5.,0.],[0.,0.,7.,0.]]]))
    torch.testing.assert_close(collapse([{'key':x,'value':x}],w)[0]['key'],x[:,2:3],atol=0,rtol=0)


def test_reject_nan_negative_and_zero_mass():
    for x in [torch.zeros(1,2,4),torch.full((1,2,4),float('nan')),torch.full((1,2,4),-1.)]:
        with pytest.raises(ValueError):weights_from_totals(x)


def test_collapse_shape_preserves_one_slot():
    x=torch.randn(3,4,8);w=weights_from_totals(torch.ones(1,3,4));out=collapse([{'key':x,'value':x}],w)
    assert out[0]['key'].shape==(3,1,8)
    torch.testing.assert_close(out[0]['key'],x.double().mean(1,keepdim=True).float())
