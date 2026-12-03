"""Bounded 1024-update restart of the selected Qwen joint-KV recipe."""
import copy,math
import numpy as np
PARENT_STEPS=4096
EXTRA_STEPS=1024
SEEDS=[1729,1730]
SIZES=['05','15']
PEAK={'keys':3e-5,'values':3e-4}
FLOOR_RATIO=.1
SNAPSHOTS=[256,512,768,1024]

def cases():return [dict(size=size,seed=seed,label=f'qwen{size}-continue-{seed}',parent_label=f'qwen{size}-x3-{seed}') for size in SIZES for seed in SEEDS]

def factor(step):return FLOOR_RATIO+(1-FLOOR_RATIO)*.5*(1+math.cos(math.pi*min(max(step,0),EXTRA_STEPS)/EXTRA_STEPS))

def restart_optimizer(optimizer,parent_state):
    import torch
    optimizer.load_state_dict(copy.deepcopy(parent_state))
    for group in optimizer.param_groups:
        assert group['name'] in PEAK and group['weight_decay']==0
        group['lr']=PEAK[group['name']];group['initial_lr']=PEAK[group['name']]
    return torch.optim.lr_scheduler.LambdaLR(optimizer,factor)

def replay_order(semantic,seed):
    semantic=np.asarray(semantic);assert semantic.shape==(8192,2)
    original=np.random.RandomState(seed).permutation(np.arange(1,8193));orders={d:np.random.RandomState(seed+2000000+10000*d).permutation(np.flatnonzero(semantic[:,0]==d)) for d in range(3)}
    used=[0,0,0];indices=[]
    for j in range(2048):
        d=j%3;indices.append(int(orders[d][used[d]]));used[d]+=1
    indices=np.asarray(indices);assert len(set(indices.tolist()))==2048
    return original[indices],semantic[indices]
