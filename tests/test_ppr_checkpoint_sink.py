import itertools
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))

import pytest
import torch
from ppr_checkpoint_sink_factorial import ARMS,compare_shared_states,contrast,CONTRASTS,validate_rows


def test_only_attention_projection_changes_are_allowed():
    key='model.layers.0.self_attn.q_proj.weight'
    base={key:torch.ones(2,2),'model.embed_tokens.weight':torch.ones(3,2)}
    up={n:t.clone() for n,t in base.items()};up[key][0,0]+=1
    checked=compare_shared_states(up,base)
    assert checked['changed_names']==[key]
    up['model.embed_tokens.weight'][0,0]+=1
    with pytest.raises(ValueError,match='non-attention'):compare_shared_states(up,base)
    with pytest.raises(ValueError,match='equals'):compare_shared_states(base,base)


def rows(labels=1):
    result=[]
    for b,label,arm in itertools.product(range(4),range(labels),ARMS):
        effect=float(arm=='uptrained_on' and b in (0,2))
        result.append(dict(arm=arm,background=str(b),label=label,family='a' if b<2 else 'b',policy='full_attention',
            generated_correct=effect,strict_generated_correct=effect,forced_choice_correct=effect,
            answer_nll=1.,answer_token_nll=1.,candidate_logps=[-1.]*8))
    return result


def test_factorial_interaction_and_background_clustering():
    a=contrast(rows(),CONTRASTS['interaction'],draws=500)
    b=contrast(rows(8),CONTRASTS['interaction'],draws=500)
    assert a['effect']==.5 and a['backgrounds']==4
    assert a==b  # extra answer variants do not become extra independent units
    reverse={k:-v for k,v in CONTRASTS['interaction'].items()}
    assert contrast(rows(),reverse,draws=100)['effect']==-.5


def test_incomplete_duplicated_or_nonfinite_cells_cannot_pass():
    data=rows();keys={(r['arm'],r['background'],r['label'],r['policy']) for r in data}
    validate_rows(data,keys)
    with pytest.raises(ValueError):validate_rows(data[:-1],keys)
    with pytest.raises(ValueError):validate_rows(data+data[:1],keys)
    data[0]['answer_nll']=float('nan')
    with pytest.raises(ValueError):validate_rows(data,keys)


def test_contrast_requires_pairing_and_rejects_duplicate_observations():
    with pytest.raises(ValueError):contrast(rows()[:-1],CONTRASTS['interaction'],draws=10)
    with pytest.raises(ValueError):contrast(rows()+rows()[:1],CONTRASTS['interaction'],draws=10)
