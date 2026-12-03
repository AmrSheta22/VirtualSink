"""Paired2x2 design and background-level analysis for the archived task gap."""
import math
import random
import statistics

ARMS=('uptrained_on','uptrained_off','pretrained_off','pretrained_on')
METRICS=('generated_correct','strict_generated_correct','forced_choice_correct','answer_nll','answer_token_nll')


def compare_shared_states(uptrained,pretrained):
    """Only the trained attention projections may differ between checkpoints."""
    import torch
    if set(uptrained)!=set(pretrained):raise ValueError('shared state names differ')
    changed=[]
    for name,a in uptrained.items():
        b=pretrained[name]
        if a.shape!=b.shape or a.dtype!=b.dtype or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError('shape/dtype/finite mismatch: '+name)
        if not torch.equal(a.cpu(),b.cpu()):
            if '.self_attn.' not in name or not any('.'+p+'.' in name for p in ('q_proj','k_proj','v_proj','o_proj')):
                raise ValueError('non-attention checkpoint change: '+name)
            changed.append(name)
    if not changed:raise ValueError('uptrained checkpoint equals pretrained state')
    return dict(shared_tensors=len(uptrained),changed_tensors=len(changed),changed_names=sorted(changed),
                unchanged_non_attention_confirmed=True)


def validate_rows(rows,expected_keys):
    keys={(r['arm'],r['background'],r['label'],r['policy']) for r in rows}
    if keys!=expected_keys or len(rows)!=len(expected_keys):raise ValueError('missing/duplicate factorial cases')
    for row in rows:
        if row['arm'] not in ARMS:raise ValueError('unknown factorial arm')
        for k in METRICS:
            if not math.isfinite(float(row[k])):raise ValueError('nonfinite factorial endpoint')
        if len(row['candidate_logps'])!=8 or not all(math.isfinite(x) for x in row['candidate_logps']):
            raise ValueError('invalid canonical candidate scores')


def contrast(rows,coefficients,metric='generated_correct',policy='full_attention',draws=10000):
    """Average labels within background; stratified paired bootstrap, one FT seed."""
    lookup={};families={}
    for row in rows:
        if row['policy']!=policy or row['arm'] not in coefficients:continue
        key=(row['background'],row['label']);values=lookup.setdefault(key,{})
        if row['arm'] in values:raise ValueError('duplicate contrast observation')
        value=float(row[metric])
        if not math.isfinite(value):raise ValueError('nonfinite contrast')
        values[row['arm']]=value;families[row['background']]=row['family']
    grouped={}
    for (background,label),values in lookup.items():
        if set(values)!=set(coefficients):raise ValueError('unpaired factorial contrast')
        grouped.setdefault(background,[]).append(sum(coefficients[a]*v for a,v in values.items()))
    if not grouped:raise ValueError('no contrast observations')
    means={b:statistics.mean(v) for b,v in grouped.items()}
    strata={f:[b for b in means if families[b]==f] for f in sorted(set(families.values()))}
    point=statistics.mean(statistics.mean(means[b] for b in bs) for bs in strata.values())
    rng=random.Random(20261108);sample=[]
    for _ in range(draws):
        sample.append(statistics.mean(statistics.mean(means[b] for b in rng.choices(bs,k=len(bs))) for bs in strata.values()))
    sample.sort()
    return dict(effect=point,exploratory_paired_background_interval95=[sample[int(.025*draws)],sample[min(draws-1,int(.975*draws))]],
        backgrounds=len(means),adaptation_training_replicates=1,by_background=means,
        scope='Conditional on one fixed seed1729 uptrained checkpoint; labels remain clustered; equal task-family weights')


CONTRASTS={
    'sink_effect_pretrained':{'pretrained_on':1,'pretrained_off':-1},
    'sink_effect_uptrained':{'uptrained_on':1,'uptrained_off':-1},
    'uptraining_effect_sinks_off':{'uptrained_off':1,'pretrained_off':-1},
    'uptraining_effect_sinks_on':{'uptrained_on':1,'pretrained_on':-1},
    'interaction':{'uptrained_on':1,'uptrained_off':-1,'pretrained_on':-1,'pretrained_off':1},
}
