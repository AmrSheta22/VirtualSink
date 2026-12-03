import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from analyze_ppr_clean import clustered_summary
from ppr_clean_analysis import paired_background_effect


def test_repeated_forwards_do_not_narrow_background_interval():
    rows=[]
    for b in range(4):
        row=dict(background=str(b),forced_choice_correct=b==0,generated_correct=b==0,answer_nll=b+1,answer_token_nll=b+1)
        rows.append(row)
    one=clustered_summary(rows,draws=1000)
    many=clustered_summary(rows*8,draws=1000)
    assert one['metrics']==many['metrics'] and many['backgrounds']==4


def test_equal_family_weight_when_stratum_sizes_differ():
    rows=[]
    for family,n,effect in [('a',4,True),('b',2,False)]:
        for b in range(n):
            for policy in ('ppr','direct'):
                rows.append(dict(background=family+str(b),family=family,cell='x',label=0,
                    policy=policy,generated_correct=effect and policy=='ppr'))
    result=paired_background_effect(rows,'ppr','direct',draws=100)
    assert result['delta']==.5
