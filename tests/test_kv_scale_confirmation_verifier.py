import json,sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
import verify_kv_scale_confirmation as independent


def test_document_seed_bootstrap_has_known_constant_effect():
    x=independent.paired(np.full((3,4),-.002))
    expected=100*np.expm1(-.002)
    assert abs(x['ppl_percent']-expected)<1e-12
    assert np.allclose(x['interval95_percent'],expected)
    assert x['book_wins']==4


def test_complete_synthetic_evidence_and_nonfinite_rejection(tmp_path,monkeypatch):
    def write(p,x):
        p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x))
    m={'initial_sha256':'init','books':{phase:[{'key':f'book{i:02d}','source':f'{phase}/{i}','token_sha256':f'target-{phase}-{i}'} for i in range(n)] for phase,n in [('dev',4),('test',20)]}}
    write(tmp_path/'prepared.json',m);write(tmp_path/'source-sha256.json',{})
    prep=independent.sha(tmp_path/'prepared.json');source=independent.sha(tmp_path/'source-sha256.json')
    policies=['natural','frozen'];devscores={};chosen={};oracle={'cached_oracle_passed':True,'mixed_original_thresholds_passed':False,'mixed_max_logit':.012}
    for arm in ['values','joint']:
        devscores[arm]={};chosen[arm]=.0003
        for tag,rate in independent.RATES:
            devscores[arm][str(rate)]={.0001:3.,.0003:2.9,.001:3.1}[rate]
            for seed in independent.SEEDS:
                label=f'{arm}-{tag}-{seed}';p=tmp_path/'training'/label
                ident={'case':{'seed':seed,'arm':arm,'value_rate':rate,'label':label},'prepared_sha256':prep,'source_sha256':source,'initial_sha256':'init'}
                write(p/'summary.json',{'identity':ident,'steps':1024,'input_tokens':4194304,'backbone_unchanged':True,'inactive_unchanged':True,'final_sha256':label})
                write(p/'oracle.json',oracle)
                (p/'metrics.jsonl').write_text(''.join(json.dumps({'step':i,'clipped':False,'gradient_global_preclip':.1})+'\n' for i in range(1,1025)))
                if rate in [.0001,.0003]:policies.append(label)
    sel={'prepared_sha256':prep,'source_sha256':source,'chosen_value_rates':chosen,'development_scores':devscores,'policies':policies};write(tmp_path/'selection.json',sel)
    results={}
    for phase in ['dev','test']:
        selected=policies if phase=='test' else [f'{a}-{t}-{s}' for a in ['values','joint'] for t,r in independent.RATES for s in independent.SEEDS]
        for policy in selected:
            if phase=='test':results[policy]=[]
            for book in m['books'][phase]:
                p=tmp_path/'results'/phase/policy/book['key'];p.mkdir(parents=True)
                v=np.full(16384,3. if policy in ['natural','frozen'] else devscores[policy.split('-')[0]][str(dict(independent.RATES)[policy.rsplit('-',1)[0].split('-',1)[1]])])
                np.save(p/'losses.npy',v);write(p/'complete.json',{'loss_sha256':independent.sha(p/'losses.npy'),'ce':float(v.mean()),'post_ce':float(v[1024:].mean())})
                identity={'book':book,'phase':phase,'policy':policy,'cache_reset':True,'prepared_sha256':prep,'source_sha256':source,'initial_sha256':'init','selection_sha256':independent.sha(tmp_path/'selection.json') if phase=='test' else None}
                if policy not in ['natural','frozen']:identity.update(checkpoint_sha256=policy,oracle=oracle)
                write(p/'identity.json',identity)
                if phase=='test':results[policy].append({r:float(v[a:b].mean()) for r,(a,b) in {'pre':(0,1020),'post':(1024,16384),'all':(0,16384),'beyond10':(10240,16384)}.items()})
    write(tmp_path/'statistics.json',{'results':results})
    monkeypatch.setattr(independent,'paired',lambda d:{'mean_ce_delta':float(d.mean())})
    verified=independent.verify(tmp_path)
    assert verified['verified_test_arrays']==280 and len(verified['qualification_flags'])==18
    assert all(not q['mixed_original_thresholds_passed'] for q in verified['qualification_flags'].values())
    bad=tmp_path/'results/test/natural/book00/losses.npy';v=np.load(bad);v[9000]=np.nan;np.save(bad,v)
    with pytest.raises(AssertionError):independent.verify(tmp_path)
