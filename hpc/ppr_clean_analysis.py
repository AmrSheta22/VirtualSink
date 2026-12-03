"""Paired background inference; no forward-level bootstrap or hidden selection."""
import math
import random
import statistics


def paired_background_effect(rows, arm, control, metric='generated_correct', draws=10000, seed=830001):
    by={};families={}
    for row in rows:
        if row['policy'] not in (arm,control): continue
        value=float(row[metric])
        if not math.isfinite(value): raise ValueError('nonfinite endpoint')
        key=(row['background'],row['cell'],row['label'],row.get('training_seed',1729))
        target=by.setdefault(key,{})
        if row['policy'] in target: raise ValueError('duplicate observation')
        target[row['policy']]=value
        f=row.get('family','single_family')
        if row['background'] in families and families[row['background']]!=f: raise ValueError('background changes family')
        families[row['background']]=f
    clusters={}
    for key,values in by.items():
        if set(values)!={arm,control}: raise ValueError('unpaired endpoint')
        clusters.setdefault((key[0],key[3]),[]).append(values[arm]-values[control])
    if not clusters: raise ValueError('no pairs')
    seeds=sorted({s for _,s in clusters}); backgrounds=sorted({b for b,_ in clusters})
    if set(clusters)!={(b,s) for b in backgrounds for s in seeds}: raise ValueError('incomplete seed/background crossing')
    effects={(b,s):statistics.mean(v) for (b,s),v in clusters.items()}
    strata={f:[b for b in backgrounds if families[b]==f] for f in sorted(set(families.values()))}
    rng=random.Random(seed); samples=[]
    for _ in range(draws):
        ss=rng.choices(seeds,k=len(seeds)) if len(seeds)>1 else seeds
        samples.append(statistics.mean(statistics.mean(effects[(b,s)]
            for b in rng.choices(bs,k=len(bs)) for s in ss) for bs in strata.values()))
    samples.sort()
    point=statistics.mean(statistics.mean(effects[(b,s)] for b in bs for s in seeds) for bs in strata.values())
    return dict(delta=point,backgrounds=len(backgrounds),training_seeds=len(seeds),
        interval95=[samples[int(.025*draws)],samples[min(draws-1,int(.975*draws))]],
        scope='Conditional on one checkpoint; no training-seed uncertainty' if len(seeds)==1 else 'Crossed background/training-seed bootstrap')
