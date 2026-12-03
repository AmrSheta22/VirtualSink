"""Evaluate immutable trained checkpoints, preserving failed mixed-path gates.

Original r2 releases/results are read-only. No parameter/decoder/training change.
This is an explicitly flagged diagnostic continuation of the original study.
"""
import argparse,json,math,os,time
from pathlib import Path
import numpy as np
import torch
from kv_factorial_plan import *
from kv_factorial_qualification import classify
from run_kv_factorial import prepared,setup,verify_sources
from run_prefix_kv import load,sha,write
from virtualsink.uptraining.prefix_kv import PrefixKVDecoder
from virtualsink.uptraining.neox_streaming import NeoXDecoder


DIAGNOSTICS={'joint-1729':'pythia-kv-factorial-20261104-gate-diagnostic',
             'keys-1730':'pythia-kv-factorial-20261104-gate-diagnostic-keys1730'}


def source_identity(root):
    return json.loads((root/'continuation.json').read_text())


def collect(root):
    meta=source_identity(root);old=Path(meta['training_root']);manifest=prepared(root)
    assert sha(old/'prepared.json')==sha(root/'prepared.json') and sha(old/'initial.pt')==sha(root/'initial.pt')
    assert sha(old/'source-sha256.json')==meta['training_source_manifest_sha256']
    for name,digest in json.loads((old/'source-sha256.json').read_text()).items():assert sha(old/'release'/name)==digest
    init=torch.load(root/'initial.pt',map_location='cpu');outcomes={};backbones=set()
    for seed,arm in training_cases():
        label=f'{arm}-{seed}';folder=old/'training'/label
        identity=json.loads((folder/'identity.json').read_text());initial=json.loads((folder/'initial.json').read_text())
        backbones.add(initial['backbone_sha256'])
        assert identity['initial_sha256']==sha(root/'initial.pt') and identity['prepared_sha256']==sha(root/'prepared.json') and identity['source_sha256']==meta['training_source_manifest_sha256']
        order=np.load(folder/'block-order.npy');assert np.array_equal(order,np.random.RandomState(seed).permutation(np.arange(1,513)))
        state=torch.load(folder/'final.pt',map_location='cpu');resume=torch.load(folder/'resume.pt',map_location='cpu')
        assert resume['step']==256 and resume['identity']==identity and set(state)==set(resume['memory'])
        assert all(torch.equal(p,resume['memory'][n]) for n,p in state.items())
        expected={f'gpt_neox.layers.{i}.attention.virtual_{kind}' for i in range(24) for kind in ['keys','values']};assert set(state)==expected
        changes={'keys':0.,'values':0.}
        for i,pair in enumerate(init):
            for kind,oldkind in [('keys','key'),('values','value')]:
                value=state[f'gpt_neox.layers.{i}.attention.virtual_{kind}']
                assert value.dtype==torch.float32 and tuple(value.shape)==(16,4,64) and torch.isfinite(value).all()
                changes[kind]+=(value.double()-pair[oldkind].double()).square().sum().item()
                if (arm=='keys' and kind=='values') or (arm=='values' and kind=='keys'):assert torch.equal(value,pair[oldkind])
        active=48 if arm=='joint' else 24
        assert len(resume['optimizer']['param_groups'])==1 and len(resume['optimizer']['param_groups'][0]['params'])==active
        assert changes['keys']>0 if arm in ['keys','joint'] else changes['keys']==0
        assert changes['values']>0 if arm in ['values','joint'] else changes['values']==0
        metrics=[json.loads(x) for x in (folder/'metrics.jsonl').read_text().splitlines()]
        assert [x['step'] for x in metrics]==list(range(1,257))
        diagnostic_path=None
        if label in DIAGNOSTICS:
            diagnostic_path=Path('/cluster/users/alex116u1/data')/DIAGNOSTICS[label]/'complete.json';d=json.loads(diagnostic_path.read_text())
            assert d['checkpoint_sha256']==sha(folder/'final.pt') and d['source_manifest_sha256']==meta['training_source_manifest_sha256']
            assert d['checkpoint_matches_step256_resume'] and d['cached_oracle_passed'] and not d['mixed_path_original_gate_passed']
            m={'max_logit':max(x['max_logit'] for x in d['errors']),'relative_l2':max(x['relative_l2'] for x in d['errors']),'target_ce':d['maximum_ce_error_fp32']}
            q=classify(d['independent_cached_oracle_max_logit'],**m,repeated_parallel=d['parallel_repeated_bitwise_equal'],repeated_streaming=d['streaming_repeated_full_vector_sha_equal'])
            assert not q['original_mixed_gate_passed']
            original_summary=None
        else:
            d=json.loads((folder/'trained-validation.json').read_text());original_summary=json.loads((folder/'summary.json').read_text())
            assert original_summary['final_sha256']==sha(folder/'final.pt') and original_summary['backbone_unchanged'] and original_summary['inactive_memory_unchanged']
            m={'max_logit':d['parallel_streaming_max_logit_error'],'relative_l2':d['parallel_streaming_max_relative_l2'],'target_ce':d['parallel_streaming_max_target_ce_error']}
            q=classify(d['oracle_max_logit_error'],**m);assert q['original_mixed_gate_passed']
        assert q['streaming_diagnostic_allowed']
        outcomes[label]={'seed':seed,'arm':arm,'steps':256,'input_tokens':1048576,'checkpoint_path':str(folder/'final.pt'),'checkpoint_sha256':sha(folder/'final.pt'),
                         'identity':identity,'initial_validation_tail_ce':initial['validation_tail_ce'],'final_validation_tail_ce':metrics[-1]['validation_tail_ce'],
                         'training_loop_seconds':metrics[-1]['elapsed_seconds'],'original_summary':original_summary,'parameter_change_l2':{k:math.sqrt(v) for k,v in changes.items()},
                         'inactive_exactly_unchanged':True,'final_matches_resume256':True,'mixed_errors':m,'qualification':q,
                         'diagnostic_evidence_path':str(diagnostic_path) if diagnostic_path else None,'diagnostic_evidence_sha256':sha(diagnostic_path) if diagnostic_path else None}
        print('CHECKPOINT_VERIFIED',label,q['qualification'],flush=True)
    assert len(backbones)==1 and len(outcomes)==9
    result={'checkpoints':outcomes,'backbone_initial_hash':next(iter(backbones)),
            'original_study_all_gates_passed':False,'original_mixed_failed_policies':[p for p,v in outcomes.items() if not v['qualification']['original_mixed_gate_passed']],
            'scope':'Diagnostic streaming continuation. Original failed gates retained, not waived or relabeled; no new training/decoder/threshold changes.'}
    assert set(result['original_mixed_failed_policies'])==set(DIAGNOSTICS)
    write(root/'checkpoint-outcomes.json',result)


@torch.no_grad()
def evaluate(root,index):
    manifest=prepared(root);outcomes=json.loads((root/'checkpoint-outcomes.json').read_text());policy,book_index=evaluation_cases()[index];book=manifest['books'][book_index]
    folder=root/'results'/policy/book['key'];folder.mkdir(parents=True,exist_ok=False);checkpoint=None;q=None
    if policy=='natural':model=load();decoder=NeoXDecoder(model,CAPACITY,4,True)
    else:
        model,_=setup(root)
        if policy!='frozen':
            record=outcomes['checkpoints'][policy];q=record['qualification'];assert q['streaming_diagnostic_allowed']
            path=Path(record['checkpoint_path']);checkpoint=sha(path);assert checkpoint==record['checkpoint_sha256']
            model.load_state_dict(torch.load(path,map_location='cpu'),strict=False)
        decoder=PrefixKVDecoder(model)
    write(folder/'identity.json',{'policy':policy,'book':book,'checkpoint_sha256':checkpoint,'initial_sha256':sha(root/'initial.pt'),
                                 'prepared_sha256':sha(root/'prepared.json'),'source_sha256':sha(root/'source-sha256.json'),
                                 'outcomes_sha256':sha(root/'checkpoint-outcomes.json'),'cache_reset':True,'original_gate_qualification':q,'diagnostic_continuation':True})
    ids=torch.tensor(np.load(book['path']),device='cuda');values=np.empty(PREDICTIONS,dtype='<f8');mass=None;start=time.monotonic()
    for i in range(PREDICTIONS):
        logits=decoder.step(ids[i]);values[i]=torch.nn.functional.cross_entropy(logits[None],ids[i+1:i+2]).item();assert math.isfinite(values[i])
        if policy!='natural':
            observed=decoder.usage().double();mass=observed if mass is None else mass+observed
        if (i+1)%512==0:
            row={'predictions':i+1,'budget':PREDICTIONS,'elapsed_seconds':time.monotonic()-start,'seconds_per_prediction':(time.monotonic()-start)/(i+1)}
            write(folder/'progress.json',row);print(policy,book['key'],json.dumps(row),flush=True)
    np.save(folder/'losses.npy',values)
    write(folder/'complete.json',{'predictions':PREDICTIONS,'loss_sha256':sha(folder/'losses.npy'),'ce':float(values.mean()),'post_ce':float(values[1024:].mean()),'elapsed_seconds':time.monotonic()-start,
                                 'virtual_usage':(mass/PREDICTIONS).cpu().tolist() if mass is not None else None,'diagnostic_continuation':True,'original_gate_qualification':q})


def report(root):
    manifest=prepared(root);outcomes=json.loads((root/'checkpoint-outcomes.json').read_text());results={};missing=[]
    for policy in evaluation_policies():
        results[policy]=[]
        for book in manifest['books']:
            folder=root/'results'/policy/book['key']
            if not (folder/'complete.json').exists():missing.append(str(folder));continue
            c=json.loads((folder/'complete.json').read_text());ident=json.loads((folder/'identity.json').read_text());v=np.load(folder/'losses.npy')
            assert v.shape==(PREDICTIONS,) and np.isfinite(v).all() and sha(folder/'losses.npy')==c['loss_sha256']
            assert abs(v.mean()-c['ce'])<1e-9 and abs(v[1024:].mean()-c['post_ce'])<1e-9
            assert ident['book']==book and ident['policy']==policy and ident['cache_reset'] and ident['diagnostic_continuation']
            assert ident['initial_sha256']==sha(root/'initial.pt') and ident['prepared_sha256']==sha(root/'prepared.json') and ident['source_sha256']==sha(root/'source-sha256.json') and ident['outcomes_sha256']==sha(root/'checkpoint-outcomes.json')
            if policy not in ['natural','frozen']:
                record=outcomes['checkpoints'][policy];assert ident['checkpoint_sha256']==record['checkpoint_sha256']==sha(Path(record['checkpoint_path']))
                assert ident['original_gate_qualification']==c['original_gate_qualification']==record['qualification']
            results[policy].append({region:float(v[begin:end].mean()) for region,begin,end in [('all',0,None),('pre',0,1020),('post',1024,None),('beyond10',10240,None)]})
    if missing:write(root/'INCOMPLETE.json',{'missing':missing,'original_study_all_gates_passed':False});raise SystemExit(2)
    contrasts={};rng=np.random.RandomState(4011729)
    def paired(d):
        boot=[]
        for _ in range(10000):
            ss=rng.randint(0,len(SEEDS),len(SEEDS));bb=rng.randint(0,BOOKS,BOOKS);boot.append(float(d[np.ix_(ss,bb)].mean()))
        return {'mean_ce_delta':float(d.mean()),'ppl_change_percent':100*math.expm1(float(d.mean())),
                'crossed_seed_book_bootstrap95_ppl_percent':(100*np.expm1(np.percentile(boot,[2.5,97.5]))).tolist(),
                'per_seed_ce_deltas':d.mean(1).tolist(),'per_book_seed_mean_ce_deltas':d.mean(0).tolist(),'per_book_seed_mean_wins':int((d.mean(0)<0).sum())}
    for arm in ARMS:
        contrasts[arm]={};a=np.asarray([[r['post'] for r in results[f'{arm}-{seed}']] for seed in SEEDS])
        for label in ['frozen','natural']:contrasts[arm][label]=paired(a-np.asarray([r['post'] for r in results[label]]))
    for left,right in [('joint','keys'),('joint','values'),('keys','values')]:
        contrasts[left+'-minus-'+right]=paired(np.asarray([[results[f'{left}-{seed}'][b]['post']-results[f'{right}-{seed}'][b]['post'] for b in range(BOOKS)] for seed in SEEDS]))
    result={'results':results,'contrasts':contrasts,'checkpoint_outcomes':outcomes,'all132_streaming_outputs_complete':True,'original_study_all_gates_passed':False,
            'protocol_deviation':'Two original mixed parallel/streaming numerical gates FAILED. Checkpoints evaluated descriptively after exact independent HF streaming oracle and bitwise-repeat evidence. No gate waived/relabelled and no checkpoint retrained. All nine prespecified checkpoints retained.',
            'scope':'Three training seeds/twelve fresh books. Cache reset/book, crossed seed/book resampling; only3seeds and multiple exploratory comparisons. Original study is not an unqualified all-gates-passed confirmation.'}
    write(root/'statistics.json',result)
    lines=['# KV factorial diagnostic streaming continuation','',result['protocol_deviation'],'',
           '**Original study all gates passed: FALSE. Streaming outputs complete:132/132.**','',
           '| Policy | Post-eviction PPL | Beyond10 windows PPL | Original mixed gate |','|---|---:|---:|---|']
    for policy in evaluation_policies():
        flag='baseline' if policy in ['natural','frozen'] else outcomes['checkpoints'][policy]['qualification']['qualification']
        lines.append('| {} | {:.6f} | {:.6f} | {} |'.format(policy,math.exp(np.mean([r['post'] for r in results[policy]])),math.exp(np.mean([r['beyond10'] for r in results[policy]])),flag))
    lines+=['','Packed training validation is separate from persistent streaming. See statistics.json for all book/seed CE and paired uncertainty; do not claim corrected family-wise significance.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n');print('DIAGNOSTIC_STREAMING_REPORT_COMPLETE_ORIGINAL_GATES_FAILED',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['collect','evaluate','report']);p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int);a=p.parse_args()
    assert os.environ.get('SLURM_JOB_ID');verify_sources(a.root);torch.set_num_threads(4)
    if a.mode=='collect':collect(a.root)
    elif a.mode=='evaluate':evaluate(a.root,a.index)
    else:report(a.root)
