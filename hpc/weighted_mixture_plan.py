"""Frozen one-slot LR and residual-MLP comparison; test is never used to select."""
import math
SEEDS=[1729,1730]
RATES=[('base',1e-4,1e-3),('k-low',3e-5,1e-3),('k-high',3e-4,1e-3),('v-low',1e-4,3e-4),('v-high',1e-4,3e-3)]
STEPS=4096
BLOCK=2048
METHODS=['direct','mlp']


def cases():
    return [dict(method=method,rate=tag,key_rate=k,value_rate=v,seed=seed,steps=STEPS,
                 label=f'{method}-{tag}-{seed}') for tag,k,v in RATES for method in METHODS for seed in SEEDS]


def schedule(step):
    return min(step/100,1.) if step<100 else .5*(1+math.cos(math.pi*(step-100)/(STEPS-100)))


def choose(scores):
    """Ties within1e-6 CE favor the original pair, then fixed declared rate order."""
    best=min(scores.values())
    return next(tag for tag,_,_ in RATES if tag in scores and scores[tag]<=best+1e-6)


def final_policies(selection):
    out=['natural','frozen']
    for method in METHODS:
        for rate in ['base',selection[method]]:
            for seed in SEEDS:
                name=f'{method}-{rate}-{seed}'
                if name not in out:out.append(name)
    return out
