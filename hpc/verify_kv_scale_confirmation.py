"""Independent scaled-study endpoint reconstruction. No measured harness imports.

Input: compact evidence mirror with prepared/selection/source manifests,
training JSON/logs and results/{dev,test}/policy/book/{identity,complete,losses}.
Checkpoint binary/content audit is an additional REQUIRED independent axis.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
SEEDS=[1729,1730,1731]
RATES=[('v1e-4',.0001),('v3e-4',.0003),('v1e-3',.001)]


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def finite(value):
    if isinstance(value,dict):return all(finite(v) for v in value.values())
    if isinstance(value,list):return all(finite(v) for v in value)
    return math.isfinite(value) if isinstance(value,float) else True


def paired(d,seed=6112026):
    assert d.ndim==2 and d.shape[0]==3 and np.isfinite(d).all()
    rng=np.random.RandomState(seed);samples=[]
    for _ in range(20000):
        s=rng.randint(0,d.shape[0],d.shape[0]);b=rng.randint(0,d.shape[1],d.shape[1]);samples.append(d[np.ix_(s,b)].mean())
    return {'mean_ce_delta':float(d.mean()),'ppl_percent':100*math.expm1(float(d.mean())),
            'interval95_percent':(100*np.expm1(np.percentile(samples,[2.5,97.5]))).tolist(),
            'interval97_5_percent':(100*np.expm1(np.percentile(samples,[1.25,98.75]))).tolist(),
            'book_wins':int((d.mean(0)<0).sum()),'per_seed_ce_delta':d.mean(1).tolist()}


def verify(root):
    m=read(root/'prepared.json');sel=read(root/'selection.json');reported=read(root/'statistics.json')
    assert len(m['books']['dev'])==4 and len(m['books']['test'])==20
    assert sel['prepared_sha256']==sha(root/'prepared.json') and sel['source_sha256']==sha(root/'source-sha256.json')
    def cell(phase,policy,book):
        p=root/'results'/phase/policy/book['key'];i=read(p/'identity.json');c=read(p/'complete.json');v=np.load(p/'losses.npy')
        assert v.shape==(16384,) and np.isfinite(v).all() and sha(p/'losses.npy')==c['loss_sha256']
        assert abs(v.mean()-c['ce'])<1e-9 and abs(v[1024:].mean()-c['post_ce'])<1e-9
        assert i['book']==book and i['phase']==phase and i['policy']==policy and i['cache_reset']
        assert i['prepared_sha256']==sha(root/'prepared.json') and i['source_sha256']==sha(root/'source-sha256.json') and i['initial_sha256']==m['initial_sha256']
        if phase=='test':assert i['selection_sha256']==sha(root/'selection.json')
        if policy not in ['natural','frozen']:
            s=read(root/'training'/policy/'summary.json');q=read(root/'training'/policy/'oracle.json')
            assert i['checkpoint_sha256']==s['final_sha256'] and i['oracle']==q and q['cached_oracle_passed'] and finite(q)
        return v
    flags={};divergences=[];gradients={};dev={};chosen={};policies=['natural','frozen']
    for seed in SEEDS:
        for arm in ['values','joint']:
            for tag,rate in RATES:
                label=f'{arm}-{tag}-{seed}';p=root/'training'/label
                if (p/'DIVERGED.json').exists():divergences.append(label);continue
                rows=[json.loads(x) for x in (p/'metrics.jsonl').read_text().splitlines()]
                assert [r['step'] for r in rows]==list(range(1,1025)) and all(finite(r) for r in rows)
                s=read(p/'summary.json');q=read(p/'oracle.json');assert s['steps']==1024 and s['input_tokens']==4194304 and s['backbone_unchanged'] and s['inactive_unchanged'] and q['cached_oracle_passed'] and finite(q)
                assert s['identity']['case']=={'seed':seed,'arm':arm,'value_rate':rate,'label':label}
                assert s['identity']['prepared_sha256']==sha(root/'prepared.json') and s['identity']['source_sha256']==sha(root/'source-sha256.json') and s['identity']['initial_sha256']==m['initial_sha256']
                flags[label]=q;gradients[label]={'clipped_steps':sum(r['clipped'] for r in rows),'max_preclip':max(r['gradient_global_preclip'] for r in rows)}
    for arm in ['values','joint']:
        dev[arm]={}
        for tag,rate in RATES:
            labels=[f'{arm}-{tag}-{s}' for s in SEEDS]
            if any(x in divergences for x in labels):continue
            dev[arm][rate]=float(np.mean([cell('dev',p,b)[1024:].mean() for p in labels for b in m['books']['dev']]))
            assert abs(dev[arm][rate]-sel['development_scores'][arm][str(rate)])<1e-12
        assert .0001 in dev[arm]
        minimum=min(dev[arm].values());chosen[arm]=min(r for r,v in dev[arm].items() if v<=minimum+1e-6)
        assert chosen[arm]==sel['chosen_value_rates'][arm]
        for rate in [chosen[arm],.0001]:
            tag=next(t for t,r in RATES if r==rate)
            for s in SEEDS:
                name=f'{arm}-{tag}-{s}'
                if name not in policies:policies.append(name)
    assert set(policies)==set(sel['policies']) and len(policies)==len(sel['policies'])
    regions={'pre':(0,1020),'post':(1024,16384),'all':(0,16384),'beyond10':(10240,16384)};means={}
    for policy in policies:
        arrays=[cell('test',policy,b) for b in m['books']['test']]
        means[policy]={r:[float(v[a:b].mean()) for v in arrays] for r,(a,b) in regions.items()}
        for n in range(20):
            for r in regions:assert abs(means[policy][r][n]-reported['results'][policy][n][r])<1e-12
    contrasts={}
    def matrix(arm,rate,region):
        tag=next(t for t,r in RATES if r==rate)
        return np.array([means[f'{arm}-{tag}-{s}'][region] for s in SEEDS])
    for region in regions:
        contrasts[region]={}
        for arm in ['values','joint']:
            selected=matrix(arm,chosen[arm],region);base=matrix(arm,.0001,region)
            for name,values in [('selected',selected),('base',base)]:
                for ref in ['natural','frozen']:
                    contrasts[region][arm+'_'+name+'_vs_'+ref]=paired(values-np.array(means[ref][region]))
            contrasts[region][arm+'_selected_vs_base']=paired(selected-base)
        contrasts[region]['joint_vs_values']=paired(matrix('joint',chosen['joint'],region)-matrix('values',chosen['values'],region))
    return {'verified_test_arrays':20*len(policies),'selected_rates':chosen,'region_ppl':{p:{r:float(np.exp(np.mean(v))) for r,v in rr.items()} for p,rr in means.items()},'contrasts':contrasts,'qualification_flags':flags,'divergences':divergences,'gradients':gradients,'limits':'Documents and paired seeds resampled; only3seeds. Checkpoint-content/asset rehash and selection-before-test execution chronology require separate audit. Intervals use independent RNG resets per contrast, not measured harness stream. No final verification until those axes also pass.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evidence-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();result=verify(a.evidence_root);a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('INDEPENDENT_ENDPOINT_RECONSTRUCTION_COMPLETE')
