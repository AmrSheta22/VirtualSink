import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from kv_packed_launch import total_gpu_seconds

def test_both_reserved_gpus_count_even_when_one_task_finishes_early():
    rows=[{'state':'RUNNING','started_epoch':100,'gpus':2,'gpu_seconds':0}]
    assert total_gpu_seconds(rows,130)==60

def test_finished_allocations_do_not_keep_accruing_and_nodes_add():
    rows=[{'state':'FINISHED','started_epoch':0,'gpus':2,'gpu_seconds':50},{'state':'RUNNING','started_epoch':100,'gpus':2,'gpu_seconds':0}]
    assert total_gpu_seconds(rows,130)==110
    assert total_gpu_seconds(rows,140)==130
