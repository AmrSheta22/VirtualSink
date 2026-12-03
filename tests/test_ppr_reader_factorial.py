"""Design checks against every frozen input, including rejected visibility."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from ppr_reader_factorial import render,CONDITIONS,VisibilityGuard


@pytest.fixture(scope='module')
def source():
    from tokenizers import Tokenizer
    root=Path(__file__).resolve().parents[1]
    parent=root/'artifacts/ppr-clean-readout-20261106-r1'
    if not parent.exists():parent=root.parent/'evidence/readout'
    tokenizer=Tokenizer.from_file(str(parent/'tokenizer.json'))
    return json.loads((parent/'development.json').read_text()),lambda s:tokenizer.encode(s,add_special_tokens=False).ids


def cases(data):
    for u in data['units']:
        for o in ('value_first','relation_first'):
            c=next(c for c in u['cells'] if c['id']==f'd0-s6144-o{o}-q23')
            for label in range(8):yield u,c,label


def test_all_labels_positions_and_factorial_independence(source):
    data,encode=source;count=0
    from ppr_clean_benchmark import materialize
    for u,c,label in cases(data):
        r={a:render(u,c,label,encode,a) for a in CONDITIONS};a=r['A'];count+=1
        assert a['input_ids']==materialize(u,c,label,encode)['input_ids']
        for condition,b in r.items():
            assert b['evidence']==a['evidence'] and len(b['evidence'])==2
            assert b['input_ids'][c['query_start']:]==c['query_tokens']
            assert b['intervention']['reserved_slots']==a['intervention']['reserved_slots']
            assert len(b['intervention']['static_generation_visibility'])==16
            for slot in a['intervention']['reserved_slots']:
                start,end=slot['start'],slot['end'];key='B' if slot['kind']=='instructions' else 'C'
                expected=r[key]['input_ids'][start:end] if condition in (key,'D') else a['input_ids'][start:end]
                assert b['input_ids'][start:end]==expected
        for condition in ('C','D'):
            kinds=[s['kind'] for s in r[condition]['intervention']['local_spans'] if s['kind']!='instructions']
            assert kinds==(['value','relation'] if c['fact_order']=='value_first' else ['relation','value'])
    assert count==192  # 12 backgrounds * both orders * all eight labels, design-only.


def test_expiring_payload_is_rejected(source):
    data,encode=source;u,c,label=next(cases(data));c=dict(c)
    # A deliberately longer query would force the earliest payload to expire.
    c['query_start']-=100;c['query_tokens']=[u['pad_id']]*100+c['query_tokens']
    with pytest.raises(ValueError,match='expires'):render(u,c,label,encode,'D')


def test_actual_gather_guard_rejects_missing_local_token():
    import torch
    from types import SimpleNamespace
    guard=object.__new__(VisibilityGuard);guard.state=SimpleNamespace(phase='generation');guard.layer=0
    guard.positions=torch.tensor([900]);guard.checked={}
    p=torch.tensor([1000]);ids=(p[:,None]-torch.arange(127,-1,-1)).expand(1,2,-1,-1).clone()
    valid=torch.ones_like(ids,dtype=torch.bool)
    guard.observe(p,ids,valid)
    valid[...,900-873]=False
    with pytest.raises(ValueError,match='payload token missing'):guard.observe(p,ids,valid)
