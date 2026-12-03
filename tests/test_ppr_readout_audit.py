import copy
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from verify_ppr_readout import audit_row


class Tokenizer:
    def token_to_id(self,text):return None
    def decode(self,ids,skip_special_tokens=False):return ' north_gate.\n'


def fixture():
    unit=dict(id='b',family='code_lookup',bridge='Intermediate',answer_texts=['north_gate']*8,answer_tokens=[[1,2]]*8)
    cell=dict(id='cell',distractors=False,distance=6144,fact_order='value_first',query_phase=23,
              value_block=64,relation_block=128)
    row=dict(background='b',family='code_lookup',cell='cell',label=0,target_text='north_gate',
        factors={k:cell[k] for k in ('distractors','distance','fact_order','query_phase')},
        generated_ids=[1,2],raw_generated_text=' north_gate.\n',generated_text=' north_gate.',
        generated_correct=True,strict_generated_correct=False,intermediate_entity_output=False,
        candidate_logps=[-2.]*8,forced_choice_correct=True,answer_nll=2.,answer_token_nll=1.,
        policy='full_attention',trace=[])
    return row,unit,cell


def test_raw_and_immutable_target_audit():
    row,unit,cell=fixture();audit_row(row,unit,cell,Tokenizer())
    row['target_text']='Intermediate'
    with pytest.raises(ValueError,match='immutable dataset'):audit_row(row,unit,cell,Tokenizer())


def test_wrong_decoded_text_and_nll_are_rejected():
    row,unit,cell=fixture();row['generated_text']='north_gate'
    with pytest.raises(ValueError,match='parser mismatch'):audit_row(row,unit,cell,Tokenizer())
    row,unit,cell=fixture();row['answer_token_nll']=99.
    with pytest.raises(ValueError,match='token NLL'):audit_row(row,unit,cell,Tokenizer())
