import itertools
import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from ppr_answer_readout import normalize_answer,strict_normalize,answer_line,competence
from analyze_ppr_clean import whole_answer_match
from ppr_clean_benchmark import build_dataset,materialize,records


@pytest.mark.parametrize('answer',['red',' RED ','red.','"red"',"'red.'",'`red`.',' " red " .'])
def test_whole_answer_format_variations(answer):
    assert normalize_answer(answer)=='red'
    assert whole_answer_match(answer,'red')


@pytest.mark.parametrize('answer',['red..','"red.".','red or blue','The answer is red.','red river',
                                  'red\nblue','red!','Zum870000b','red_extra','"red`'])
def test_wrong_answers_are_not_rescued(answer):
    assert normalize_answer(answer)!='red'
    assert not whole_answer_match(answer,'red')


def test_strict_endpoint_is_retained():
    assert normalize_answer('red.')=='red'
    assert strict_normalize('red.')!='red'


def test_readout_prefix_blank_and_eos_handling():
    assert answer_line('\n\n red.\n')==(' red.',True,'newline')
    assert answer_line('\n\n\n')==('',True,'excess_blank_lines')
    assert answer_line('\n red',ended=True)==(' red',True,'eos')
    assert answer_line('\n red')==(' red',False,'incomplete')
    assert answer_line(' north_gate\n')==(' north_gate',True,'newline')
    assert normalize_answer('"north_gate".')=='north_gate'
    assert normalize_answer('north gate')!='north_gate'


def test_competence_requires_both_language_and_remote_access():
    summary={p:{'task':{'generated_correct':.75}} for p in
             ('full_attention','whole_question_oracle','near_copy','near_full_attention')}
    assert competence(summary,['task'])
    summary['near_full_attention']['task']['generated_correct']=.625
    assert not competence(summary,['task'])
    summary['near_full_attention']['task']['generated_correct']=1.
    summary['full_attention']['task']['generated_correct']=0.
    summary['whole_question_oracle']['task']['generated_correct']=0.
    assert not competence(summary,['task'])


def test_repaired_prompt_is_paired_and_disjoint_from_seen_screen():
    from tokenizers import Tokenizer
    import os
    root=Path(__file__).resolve().parents[1]
    path=Path(os.environ.get('PPR_CLEAN_TOKENIZER',root/'artifacts/swa-weak-diffusion-20261105-r1/tokenizer.json'))
    if not path.exists():pytest.skip('pinned tokenizer absent')
    tokenizer=Tokenizer.from_file(str(path));encode=lambda s:tokenizer.encode(s,add_special_tokens=False).ids
    data=build_dataset(encode,readout='qa-v2',seed_start=870000)
    assert len(data['units'])==12 and data['examples']==384
    for unit in data['units']:
        assert unit['background_seed']>=870000
        for cell in unit['cells']:
            question=tokenizer.decode(cell['query_tokens'])
            assert question.startswith('\nQuestion:') and question.endswith('\nAnswer:')
            assert unit['bridge'] not in question
            if unit['family']=='code_lookup':assert 'locations[aliases[' in question
            for label in unit['labels']:
                row=materialize(unit,cell,label,encode,near=True)
                assert len(row['input_ids'])==cell['length']
