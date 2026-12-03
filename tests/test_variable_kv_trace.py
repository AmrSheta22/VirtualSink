import hashlib,json,sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from variable_kv_trace import make_trace,all_traces,state_hash
from replay_variable_kv import RequestCache,apply,current_hash,summarize_contrast


def test_method_blind_traces_repeat_and_have_broad_capacity_variation():
    traces=all_traces();assert len(traces)==30
    capacities=[];up=down=0
    for trace in traces.values():
        assert trace==make_trace(trace['profile'],trace['tier'],trace['seed'])
        requests={};buffers={};group={}
        for event in trace['events']:group.setdefault(event['tick'],[]).append(event)
        for tick in range(trace['ticks']):
            for e in group.get(tick,[]):
                op=e['op'];i=e['id']
                if op=='arrive':
                    capacities.append(e['capacity']);requests[i]=[e['capacity'],min(e['prefill'],e['capacity']-4),e['prefill']]
                elif op=='depart':del requests[i]
                elif op=='append':requests[i][1]=min(requests[i][0]-4,requests[i][1]+e['tokens']);requests[i][2]+=e['tokens']
                elif op=='resize':
                    up+=e['capacity']>requests[i][0];down+=e['capacity']<requests[i][0]
                    requests[i][0]=e['capacity'];requests[i][1]=min(requests[i][1],e['capacity']-4)
                elif op=='buffer_alloc':buffers[i]=e['bytes']
                elif op=='buffer_free':del buffers[i]
            assert state_hash(requests,buffers)==trace['checks'][tick]['state_sha256']
    assert min(capacities)<=256 and max(capacities)>=7000 and len(set(capacities))>100
    assert up>0 and down>0


@pytest.mark.parametrize('layout',['packed','separate','packed_arena'])
def test_resize_wrap_and_eviction_preserve_real_data_and_prefix(layout):
    torch.set_num_threads(1);torch.manual_seed(1729)
    pairs=[(torch.randn(2,4,8),torch.randn(2,4,8)) for _ in range(2)]
    c=RequestCache(layout,pairs,12,1)
    expected=[];total=0
    for op,value in [('append',3),('append',17),('resize',7),('append',2),('resize',23),('append',31),('resize',11),('append',1)]:
        if op=='append':
            c.append(value);expected=(expected+list(range(total,total+value)))[-(c.capacity-4):];total+=value
        else:
            old_memory=[t.data_ptr() for pair in c.memory for t in pair]
            c=c.resized(value);expected=expected[-(value-4):]
            if layout=='separate':assert old_memory==[t.data_ptr() for pair in c.memory for t in pair]
        c.validate(pairs,full=True);assert c.total==total and c.count==len(expected)
        start=(c.write-c.count)%c.ring
        order=(torch.arange(c.count)+start)%c.ring
        for layer in range(2):
            k,v=c.real(layer);actual=k[0,0,:,0].index_select(0,order)
            assert torch.equal(actual,torch.tensor(expected,dtype=torch.float32)+32768)


def test_matched_event_replay_has_identical_logical_state_for_all_layouts():
    torch.set_num_threads(1);pairs=[(torch.zeros(2,4,8),torch.zeros(2,4,8)) for _ in range(2)]
    events=[{'op':'arrive','id':1,'capacity':11,'prefill':3},{'op':'append','id':1,'tokens':8},
            {'op':'buffer_alloc','id':3,'bytes':1024},{'op':'resize','id':1,'capacity':7},
            {'op':'arrive','id':2,'capacity':17,'prefill':12},{'op':'resize','id':1,'capacity':21},
            {'op':'append','id':1,'tokens':4},{'op':'buffer_free','id':3},{'op':'depart','id':2}]
    hashes=[]
    for layout in ['packed','separate','packed_arena']:
        requests={};buffers={};trace=[]
        for e in events:
            apply(e,requests,buffers,pairs,layout)
            for c in requests.values():c.validate(pairs,full=True)
            trace.append(current_hash(requests,buffers))
        hashes.append(trace)
    assert hashes[0]==hashes[1]==hashes[2]


def test_third_control_cannot_shorten_primary_pair_or_hide_transient_peaks():
    def samples(n,base):
        return [{'tick':i,'inactive_split_bytes.all.current':base+i,'reserved_bytes.all.peak':100+i,
                 'inactive_split_bytes.all.peak':50+i} for i in range(n)]
    trials={'packed':{'samples':samples(5,10)},'separate':{'samples':samples(5,20)},'packed_arena':{'samples':samples(1,0)}}
    result=summarize_contrast(trials,'packed','separate',1)
    assert result['common_ticks']==5 and result['common_measured_ticks']==4
    assert result['metrics']['packed']['peak_reserved']==104
    assert result['metrics']['packed']['peak_holes']==54
    assert result['right_minus_left_mean_holes_mib']==10/2**20


def test_no_measurement_after_early_oom_is_not_reported_as_zero_fragmentation():
    result=summarize_contrast({'packed':{'samples':[]},'separate':{'samples':[]}},'packed','separate',60)
    assert result['common_measured_ticks']==0 and result['right_minus_left_mean_holes_mib'] is None
