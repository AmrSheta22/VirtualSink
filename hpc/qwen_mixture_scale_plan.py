"""User-approved two-size, two-rate, two-seed joint KV study, no warmup."""
import math
SEEDS=[1729,1730]
SIZES=['05','15']
RATES=[('x3',3e-4,3e-3),('x10',1e-3,1e-2)]
STEPS=4096
BLOCK=2048
INPUT_TOKENS=16777216
MODELS={'05':('Qwen/Qwen2.5-0.5B','060db6499f32faf8b98477b0a26969ef7d8b9987'),
        '15':('Qwen/Qwen2.5-1.5B','8faed761d45a263340a0528343f099c05c9a4323')}

def cases():
    return [dict(size=size,rate=tag,key_rate=k,value_rate=v,seed=seed,label=f'qwen{size}-{tag}-{seed}') for size in SIZES for tag,k,v in RATES for seed in SEEDS]

def factor(step):return .5*(1+math.cos(math.pi*min(step,STEPS)/STEPS))

def policies(size):return ['natural','frozen']+[c['label'] for c in cases() if c['size']==size]

def choose(scores):
    best=min(scores.values());return next(tag for tag,_,_ in RATES if tag in scores and scores[tag]<=best+1e-6)
