import copy
import itertools
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from ppr_clean_benchmark import build_dataset,materialize
from ppr_clean_router import content_scores,index_keys,prefix_graph,graph_routes,evidence_metrics
from ppr_clean_model import joint_attention
from ppr_clean_analysis import paired_background_effect


@pytest.fixture(scope='module')
def encode():
    from tokenizers import Tokenizer
    root=Path(__file__).resolve().parents[1]
    path=Path(os.environ.get('PPR_CLEAN_TOKENIZER',root/'artifacts/swa-weak-diffusion-20261105-r1/tokenizer.json'))
    if not path.exists(): pytest.skip('pinned tokenizer not present')
    tok=Tokenizer.from_file(str(path))
    return lambda s:tok.encode(s,add_special_tokens=False).ids


def test_factorial_pairing_and_no_leakage(encode):
    data=build_dataset(encode,backgrounds_per_family=1)
    assert len(data['units'])==3 and data['examples']==96
    for unit in data['units']:
        assert len({tuple(c[k] for k in ('distractors','distance','fact_order','query_phase')) for c in unit['cells']})==16
        for cell in unit['cells']:
            row=materialize(unit,cell,unit['labels'][0],encode)
            assert (len(row['input_ids'])-1)%32==cell['query_phase']
            if unit['family']!='color_bridge':assert len(row['answer_tokens'])>2
            if cell['fact_order']=='value_first':assert cell['value_block']<cell['relation_block']
            else:assert cell['relation_block']<cell['value_block']


def test_splits_and_background_randomization(encode):
    a=build_dataset(encode,backgrounds_per_family=2)
    b=build_dataset(encode,split='confirmation',backgrounds_per_family=1)
    assert not ({u['entity'] for u in a['units']}&{u['entity'] for u in b['units']})
    assert a['units'][0]['base'][400:800]!=a['units'][1]['base'][400:800]
    assert a==build_dataset(encode,backgrounds_per_family=2)


def test_head_averaging_loses_signal_and_read_budget_fixed():
    query=torch.tensor([[[[1.,0.]], [[-1.,0.]]]])
    keys=torch.tensor([[[[1.,0.]],[[0.,1.]]]])
    mean=content_scores(query,keys)
    maximum=content_scores(query,keys,aggregation='max_score')
    assert torch.equal(mean,torch.zeros_like(mean))
    assert maximum[0,0,0]>maximum[0,0,1]


def test_quest_bound_and_representatives_are_actual_keys():
    torch.manual_seed(9);keys=torch.randn(2,64,5);queries=torch.randn_like(keys)
    q=torch.randn(2,3,7,5)
    exact=content_scores(q,index_keys(keys,kind='exact'),cosine=False,aggregation='max_score')
    bound=content_scores(q,index_keys(keys,kind='quest'),cosine=False,aggregation='max_score',kind='quest')
    assert (bound>=exact-1e-6).all()
    reps=index_keys(keys,kind='representative',queries=queries)
    assert reps.shape==(2,2,4,5)
    for g,m,r in itertools.product(range(2),range(2),range(4)):
        assert (keys[g,m*32:(m+1)*32]==reps[g,m,r]).all(-1).any()
    with pytest.raises(ValueError):content_scores(q,index_keys(keys,kind='quest'),kind='quest')


def test_future_graph_features_cannot_change_prefix():
    torch.manual_seed(2);features=torch.randn(6,4);available=torch.tensor([31,63,95,127,159,191])
    ids,p=prefix_graph(features,available,100,degree=2)
    features[3:]=10000*torch.randn_like(features[3:])
    ids2,p2=prefix_graph(features,available,100,degree=2)
    assert torch.equal(ids,torch.tensor([0,1,2])) and torch.equal(ids,ids2) and torch.equal(p,p2)
    assert torch.allclose(p.sum(-1),torch.ones(3)) and p[0,1:].sum()>0
    _,back=prefix_graph(features,available,100,degree=2,backward=True)
    assert back[0,0]==1 and back.triu(1).sum()==0


def test_literal_restart_and_one_hop_analytic_reference():
    p=torch.tensor([[0.,1.,0.],[0.,0.,1.],[0.,0.,1.]])
    scores=torch.tensor([3.,1.,0.]);alpha=.15
    direct=graph_routes(scores,p,seeds=1)
    one=graph_routes(scores,p,method='one_hop',seeds=1)
    pi1=graph_routes(scores,p,method='ppr',steps=1,seeds=1)
    pi2=graph_routes(scores,p,method='ppr',steps=2,seeds=1)
    torch.testing.assert_close(pi1,(1-alpha)*direct)
    torch.testing.assert_close(pi2,(1-alpha)*one)
    assert graph_routes(scores,p,method='ppr',steps=4,seeds=1)[2]>0
    with pytest.raises(ValueError):graph_routes(scores,p*2)
    assert evidence_metrics(one,{0,1})['joint']['2']


def test_reference_joint_attention_against_dense_and_cached_subset():
    torch.manual_seed(8);q=torch.randn(1,2,210,4);k=torch.randn_like(q);v=torch.randn_like(q)
    sinks=torch.randn(1,2,210,4);sv=torch.randn(2,4,4)
    positions=torch.arange(210)
    actual,mass=joint_attention(q,k,v,sinks,sv,positions)
    logits=q@k.transpose(-1,-2)/2
    logits=logits.masked_fill(positions[None,:]>positions[:,None],-torch.inf)
    w=torch.cat((logits,sinks),-1).softmax(-1)
    expected=w[...,:210]@v+w[...,210:]@sv
    torch.testing.assert_close(actual,expected)
    later,lm=joint_attention(q[...,-1:,:],k,v,sinks[...,-1:,:],sv,positions[-1:])
    torch.testing.assert_close(later,actual[...,-1:,:])
    remote=torch.tensor([[[[0,1]],[[0,1]]]])
    sparse,sm=joint_attention(q[...,-1:,:],k,v,sinks[...,-1:,:],sv,positions[-1:],window=128,remote=remote)
    allowed=torch.zeros(210,dtype=torch.bool);allowed[:64]=True;allowed[-128:]=True
    logits=q[...,-1:,:]@k.transpose(-1,-2)/2
    sw=torch.cat((logits.masked_fill(~allowed,-torch.inf),sinks[...,-1:,:]),-1).softmax(-1)
    torch.testing.assert_close(sparse,sw[...,:210]@v+sw[...,210:]@sv)
    with pytest.raises(ValueError):joint_attention(q[...,-1:,:],k,v,sinks[...,-1:,:],sv,positions[-1:],window=128,
        remote=torch.tensor([[[[0,3]],[[0,3]]]]))


def test_legacy_frozen_prefix_coordinates_without_new_attribute():
    from types import SimpleNamespace
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    from ppr_clean_model import CleanDecoder
    from virtualsink.uptraining.alternating_windows import rotate
    torch.manual_seed(3)
    a=SimpleNamespace(window_size=128,rope_theta=10000.,heads=2,kv_heads=1,head_dim=4,
        frozen_sink_keys=torch.randn(1,1,4,4),frozen_sink_values=torch.randn(1,1,4,4))
    q=torch.randn(1,2,3,4);positions=torch.tensor([0,127,257])
    logits,values=CleanDecoder(None,None,'mean_stale',0).sink(a,q,positions)
    expected=rotate(q,positions.clamp(max=127)+4,10000.)@rotate(a.frozen_sink_keys,torch.arange(4),10000.).repeat_interleave(2,1).transpose(-1,-2)/2
    torch.testing.assert_close(logits,expected)
    assert values.shape==(2,4,4)


@pytest.mark.parametrize('policy',('full_attention','near_full_attention'))
def test_full_attention_controls_have_no_virtual_sinks(policy):
    from ppr_clean_model import CleanDecoder
    torch.manual_seed(19)
    q,k,v=[torch.randn(1,2,37,4) for _ in range(3)]
    positions=torch.arange(37)
    # No frozen buffers are needed or accessed by either full-attention control.
    sinks,values=CleanDecoder(None,None,policy,0).sink(object(),q,positions)
    assert sinks is None and values is None
    actual,mass=joint_attention(q,k,v,sinks,values,positions)
    expected=torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True)
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(mass,torch.ones_like(mass))
    cached,_=joint_attention(q[...,-1:,:],k,v,None,None,positions[-1:])
    torch.testing.assert_close(cached,actual[...,-1:,:])
    with pytest.raises(ValueError):
        joint_attention(q,k,v,None,torch.zeros(2,4,4),positions)


def test_backgrounds_not_forwards_and_crossed_seeds():
    rows=[]
    for b,seed,label,policy in itertools.product(range(4),(1729,2718,3141),range(8),('ppr','direct')):
        rows.append(dict(background=str(b),cell='x',label=label,training_seed=seed,policy=policy,
                         generated_correct=policy=='ppr' and b==0))
    effect=paired_background_effect(rows,'ppr','direct',draws=500)
    assert effect['backgrounds']==4 and effect['training_seeds']==3 and effect['delta']==.25
    with pytest.raises(ValueError):paired_background_effect(rows[:-1],'ppr','direct',draws=10)
    with pytest.raises(ValueError):paired_background_effect(rows+rows[:1],'ppr','direct',draws=10)
