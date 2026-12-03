"""Continue frozen 1.4B endpoints using independently gated reference arithmetic."""
import argparse,gc,json,math,os,shutil,sys
from pathlib import Path
import numpy as np
import torch
from reference_math_prefix import bind_modules,ReferenceMathPrefixDecoder


def configure(root):
    extension=bind_modules();extension.experiment.verify_sources(root);extension.bind(root)
    return extension


def prepare(root):
    extension=configure(root);base=extension.base
    parent=Path(json.loads((root/'recovery-provenance.json').read_text())['parent'])
    original_manifest=json.loads((parent/'source-sha256.json').read_text())
    current_manifest=json.loads((root/'source-sha256.json').read_text())
    assert all(current_manifest[name]==digest for name,digest in original_manifest.items())
    metadata=json.loads((root/'prepared.json').read_text())
    for name,digest in metadata['assets'].items():assert base.sha(name)==digest,name
    records={}
    for case in extension.experiment.cases():
        old=parent/'training'/case['label'];new=root/'training'/case['label'];new.mkdir()
        summary=json.loads((old/'qualification-input.json').read_text())
        state=torch.load(old/'final.pt',map_location='cpu');resume=torch.load(old/'resume.pt',map_location='cpu')
        assert summary['steps']==case['steps']==resume['step'] and resume['scheduler']['last_epoch']==case['steps']
        assert all(torch.equal(v,resume['memory'][name]) and torch.isfinite(v).all() for name,v in state.items())
        assert base.sha(old/'final.pt')==summary['final_sha256']
        metrics=[json.loads(x) for x in (old/'metrics.jsonl').read_text().splitlines()]
        assert [row['step'] for row in metrics]==list(range(1,case['steps']+1))
        assert all(math.isfinite(row['lm_ce']) and math.isfinite(row['gradient_global_preclip']) for row in metrics)
        original_identity=summary['identity'];summary['identity']={**original_identity,'source_sha256':base.sha(root/'source-sha256.json')}
        summary['original_training_identity']=original_identity
        summary['evaluation_backend']='combined official GPTNeoX _attn; original parallel training unchanged'
        summary['parent_checkpoint']=str(old/'final.pt');summary['no_new_optimizer_updates']=True
        historical={name:json.loads((old/name).read_text()) for name in ['oracle.json','summary.json'] if (old/name).exists()}
        historical['qualification_attempts']=[json.loads(f.read_text()) for f in sorted((old/'qualification-attempts').glob('*.json'))]
        (new/'final.pt').symlink_to(old/'final.pt')
        for name in ['resume.pt','metrics.jsonl','updates.jsonl','block-order.npy','initial.json']:
            if (old/name).exists():(new/name).symlink_to(old/name)
        base.write(new/'historical-qualification.json',historical)
        base.write(new/'qualification-input.json',summary)
        records[case['label']]={'checkpoint_sha256':summary['final_sha256'],'steps':case['steps'],
            'historical_cached_pass':historical.get('oracle.json',{}).get('cached_oracle_passed',False),
            'backbone_unchanged':summary['backbone_unchanged'],'clipped_steps':sum(row['clipped'] for row in metrics)}
    assert base.sha(root/'prepared.json')==base.sha(parent/'prepared.json')
    base.write(root/'preparation-audit.json',{'checkpoints':records,'parent_scientific_sources_unchanged':True,
        'all_training_endpoints_reused_without_update':True,'completed_old_dev_cells':len(list((parent/'results/dev').glob('*/*/complete.json'))),
        'old_dev_cells_not_reused_due_to_changed_evaluation_arithmetic':True})
    print('PREPARATION_AUDIT_PASSED',json.dumps(records),flush=True)


def baseline_gate(root):
    extension=configure(root);base=extension.base
    # Initializer and natural control also use the exact same corrected decoder.
    baseline=extension.scale.oracle(root)
    model,_=extension.factorial.setup(root);control=extension.experiment.NeoXDecoder(model,1024,4,True)
    from run_pythia_cache_intervention import NaturalCommon
    natural=NaturalCommon(model,1024);maximum=0.
    ids=np.load(base.ASSETS/'data/pythia28-test.npz')['book000'][:2306]
    with torch.no_grad():
        for i,t in enumerate(ids):
            a=control.step(torch.tensor(int(t),device='cuda'));b=natural.step(torch.tensor(int(t),device='cuda'))
            error=extension.finite_errors(a,b)[0];maximum=max(maximum,error)
            torch.testing.assert_close(a,b,atol=.003,rtol=.0001)
            if (i+1)%512==0:print('NATURAL_COMMON_GATE',i+1,maximum,flush=True)
    del model,control,natural,a,b;gc.collect();torch.cuda.empty_cache()
    base.write(root/'validation.json',{**baseline,'natural_common_max_logit':maximum,'source_sha256':base.sha(root/'source-sha256.json')})


def admit(root):
    extension=configure(root);base=extension.base
    gate=json.loads((root/'validation.json').read_text())
    assert gate['cached_oracle_passed'] and gate['source_sha256']==base.sha(root/'source-sha256.json')
    for case in extension.experiment.cases():
        p=root/'training'/case['label'];summary=json.loads((p/'summary.json').read_text());oracle=json.loads((p/'oracle.json').read_text())
        assert summary['final_sha256']==base.sha(p/'final.pt') and oracle['cached_oracle_passed']
    base.write(root/'all-checkpoints-qualified.json',{'source_sha256':base.sha(root/'source-sha256.json'),
        'qualified':[case['label'] for case in extension.experiment.cases()],
        'original_failed_attempts_preserved':True,'tolerances':{'atol':.003,'rtol':.0001},'new_optimization_steps':0})


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','gate','qualify-one','admit','review','report']);p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int);a=p.parse_args()
    assert os.environ.get('SLURM_JOB_ID');torch.set_num_threads(4)
    if a.mode=='prepare':prepare(a.root)
    elif a.mode=='gate':baseline_gate(a.root)
    elif a.mode=='qualify-one':
        extension=configure(a.root);extension.experiment.qualify(a.root,a.index)
    elif a.mode=='admit':admit(a.root)
    else:
        extension=configure(a.root)
        if a.mode=='review':extension.experiment.review(a.root)
        else:extension.experiment.report(a.root)


if __name__=='__main__':main()
