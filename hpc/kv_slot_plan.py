"""Fixed slot-count comparison using the parent mixture's semantic order."""
import math
import numpy as np

SLOTS = [1, 4, 8]
SEEDS = [1729, 1730]
BLOCK = 2048
BLOCKS = 4096
STEPS = 2048
CAPACITY = 1024


def cases():
    return [dict(seed=s, arm='joint', value_rate=1e-3, condition='mixture',
                 blocks=BLOCKS, steps=STEPS, label=f'mixture-{STEPS}-{s}') for s in SEEDS]


def factor(step, steps=STEPS):
    return min(step/100, 1.) if step < 100 else .5*(1+math.cos(math.pi*(step-100)/(steps-100)))


def pack(path, pools, desired, seed):
    """Invert only storage order; inherited optimizer consumes the exact prefix."""
    assert desired.shape == (BLOCKS, 2)
    assert len(set(map(tuple, desired.tolist()))) == BLOCKS
    order = np.random.RandomState(seed).permutation(np.arange(1, BLOCKS+1))
    # Build in host RAM: random mmap writes stall badly on the shared filesystem.
    out = np.empty((BLOCKS+1)*BLOCK, dtype='<i8')
    out[:BLOCK] = pools[0][:BLOCK]
    for dst, (domain, block) in zip(order, desired):
        out[dst*BLOCK:(dst+1)*BLOCK] = pools[domain][block*BLOCK:(block+1)*BLOCK]
    out.tofile(path)


def policies():
    return ['natural'] + [f'frozen{s}' for s in SLOTS] + [f's{s}-{seed}' for s in SLOTS for seed in SEEDS]


def decode_policy(policy):
    if policy == 'natural':
        return 4, None
    if policy.startswith('frozen'):
        return int(policy[6:]), None
    slots, seed = policy[1:].split('-')
    return int(slots), int(seed)
