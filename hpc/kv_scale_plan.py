"""Frozen scaled-data/value-LR design. Confirmation is sealed until selection."""
SEEDS=[1729,1730,1731]
ARMS=['values','joint']
VALUE_RATES=[1e-4,3e-4,1e-3]
KEY_RATE=1e-4
STEPS=1024
WARMUP=100
BLOCK=2048
TRAIN_BLOCKS=2048
DEV_BOOKS=4
TEST_BOOKS=20
PREDICTIONS=16384
CAPACITY=1024


def rate_tag(rate):return {1e-4:'v1e-4',3e-4:'v3e-4',1e-3:'v1e-3'}[rate]


def training_cases():
    return [{'seed':s,'arm':a,'value_rate':r,'label':f'{a}-{rate_tag(r)}-{s}'}
            for s in SEEDS for a in ARMS for r in VALUE_RATES]


def choose_rate(scores):
    assert scores and set(scores).issubset(set(VALUE_RATES))
    best=min(scores.values())
    return min(rate for rate,score in scores.items() if score<=best+1e-6)


def final_policies(selection):
    policies=['natural','frozen']
    for arm in ARMS:
        for rate in sorted({1e-4,selection[arm]}):
            policies.extend(f'{arm}-{rate_tag(rate)}-{seed}' for seed in SEEDS)
    return policies


def schedule_factor(step):
    import math
    return min(step/WARMUP,1.) if step<WARMUP else .5*(1+math.cos(math.pi*(step-WARMUP)/(STEPS-WARMUP)))
