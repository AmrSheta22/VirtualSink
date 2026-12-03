"""Collect weak-diffusion evidence and independently verify completed cases.

Run --collect during monitoring. At completion use --collect --proof so final
verification also independently hashes remote checkpoints/assets/token orders.
No training or GPU work is executed by this verifier.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import statistics
import struct

import torch

REPO=Path(__file__).resolve().parents[1]
LOCAL=REPO/'artifacts/swa-weak-diffusion-20261105-r1'
BIB='/cluster/users/alex116u1/data/swa-weak-diffusion-20261105-r1'
MOH='/nfs/slurm/alex005/VirtualSink/experiments/swa-diffusion-warmstart-20261104-r1-mohesr'
ENV={'bibalex':'/cluster/users/alex116u1/data/phase3-k80-20260909/environment/bin/python',
     'mohesr':'/nfs/slurm/alex005/VirtualSink/venv-modern/bin/python'}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())


def collect(proof):
    from bibalex_remote import connect as bib_connect
    from deploy_mohesr_full512 import connect as host_connect
    plan=read(LOCAL/'plan.json');assigned=[]
    errors={}
    for cluster,root in [('bibalex',BIB)]:
        client=None
        try:
            client=(bib_connect() if cluster=='bibalex' else host_connect(
                'hpclogin.mohesr.gov.eg','alex005','private_mohesr','known_hosts_mohesr',
                (REPO/'server_access/password_mohesr.txt').read_text().strip()))
            dst=LOCAL/'evidence'/cluster;dst.mkdir(parents=True,exist_ok=True)
            with client.open_sftp() as s:
                def fetch(name):
                    path=dst/name;path.parent.mkdir(parents=True,exist_ok=True)
                    s.get(root+'/'+name,str(path))
                for name in ['plan.json','identity.json','source-sha256.json','frozen-prefix.pt','jobs.tsv','probe.json','diagnostics.json','probe-qualification.json']:fetch(name)
                for index,case in enumerate(plan['cases']):
                    if (index in assigned)!=(cluster=='mohesr'):continue
                    base='results/'+case['id']
                    try:attempts=s.listdir(root+'/'+base)
                    except FileNotFoundError:continue
                    for attempt in attempts:
                        if not re.fullmatch(r'attempt-\d+',attempt):continue
                        folder=base+'/'+attempt
                        available=s.listdir(root+'/'+folder)
                        for name in ['config.json','progress.json','metrics.jsonl','validation.json','complete.json','FAILED.json','final-prefix.pt','retrieval.json']:
                            if name in available:fetch(folder+'/'+name)
            if proof:
                # Independent standard-library checks, avoiding imported training/report code.
                code=r'''import hashlib,json,mmap,struct
from pathlib import Path
r=Path(ROOT)
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
identity=json.loads((r/'identity.json').read_text());plan=json.loads((r/'plan.json').read_text())
proof={'assets':{p:digest(p) for p in identity['assets']},'source':{n:digest(r/'release'/n) for n in json.loads((r/'source-sha256.json').read_text())},'cases':{},'training_tokens':{}}
for p in (r/'results').glob('*/attempt-*/complete.json'):
 row=json.loads(p.read_text())
 proof['cases'][str(p.parent.relative_to(r))]={'checkpoint':digest(p.parent/'checkpoint.pt'),'prefix':digest(p.parent/'final-prefix.pt'),'metrics':digest(p.parent/'metrics.jsonl'),'retrieval':digest(p.parent/'retrieval.json')}
with (Path(plan['data_dir'])/'train.bin').open('rb') as f:
 stream=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
 for seed,order in plan['training_order'].items():
  h=hashlib.sha256()
  for i in order:h.update(struct.pack('<512q',*struct.unpack_from('<512I',stream,i*512*4)))
  proof['training_tokens'][seed]=h.hexdigest()
 stream.close()
print(json.dumps(proof))
'''.replace('ROOT',repr(root))
                command=ENV[cluster]+' -c '+shlex.quote(code)
                if cluster=='mohesr':command='ssh -o BatchMode=yes manage2 '+shlex.quote(command)
                _,out,_=client.exec_command(command);out.channel.set_combine_stderr(True)
                raw=out.read().decode()
                if out.channel.recv_exit_status():raise RuntimeError('independent remote proof failed: '+raw)
                obj=json.loads(raw);(dst/'remote-proof.json').write_text(json.dumps(obj,indent=2)+'\n')
        except Exception as exc:
            errors[cluster]=type(exc).__name__+': '+str(exc)
        finally:
            if client:client.close()
    return errors


def verify():
    plan=read(LOCAL/'plan.json');assigned=[]
    rows=[];pending=[];proof_missing=[];errors=[];steps_checked=0
    identities={};source_maps={};plans={};prefixes={}
    for cluster in ['bibalex']:
        root=LOCAL/'evidence'/cluster
        if not (root/'identity.json').exists():continue
        identities[cluster]=read(root/'identity.json');source_maps[cluster]=read(root/'source-sha256.json');plans[cluster]=read(root/'plan.json')
        prefixes[cluster]=torch.load(root/'frozen-prefix.pt',map_location='cpu',weights_only=True)
        h=hashlib.sha256()
        for k,v in prefixes[cluster]:h.update(k.numpy().tobytes());h.update(v.numpy().tobytes())
        assert h.hexdigest()==identities[cluster]['prefix_tensor_sha256']
        assert sha(root/'frozen-prefix.pt')==identities[cluster]['prefix_file_sha256']
        assert identities[cluster]['weak_gate']['passed'] and identities[cluster]['weak_gate']['pinned_sink_coordinates']
        assert identities[cluster]['gate']['passed']
        assert sha(root/'plan.json')==sha(LOCAL/'plan.json')
        assert sha(root/'source-sha256.json')==sha(LOCAL/'source-sha256.json')
        assert sha(root/'frozen-prefix.pt')==plan['canonical_prefix_file_sha256']
    if len(plans)==2:
        strip=lambda p:{k:v for k,v in p.items() if k not in ['data_dir','remote_root']}
        assert strip(plans['bibalex'])==strip(plans['mohesr'])==strip(plan)
        assert all(source_maps['mohesr'][k]==v for k,v in source_maps['bibalex'].items())
        assert identities['bibalex']['prefix_file_sha256']==identities['mohesr']['prefix_file_sha256']
        assets=lambda i:{Path(k).name:v for k,v in i['assets'].items() if Path(k).name!='manifest.json'}
        assert assets(identities['bibalex'])==assets(identities['mohesr'])
    for index,case in enumerate(plan['cases']):
        cluster='mohesr' if index in assigned else 'bibalex';root=LOCAL/'evidence'/cluster
        attempts=sorted((root/'results'/case['id']).glob('attempt-*/complete.json'))
        if not attempts:pending.append(case['id']);continue
        path=attempts[-1];folder=path.parent;r=read(path);c=read(folder/'config.json')
        assert r['case']==c['case']==case
        for key,name in [('plan_sha256','plan.json'),('identity_sha256','identity.json'),('source_manifest_sha256','source-sha256.json')]:
            assert r[key]==c[key]==sha(root/name)
        order=plan['training_order'][str(case['seed'])]
        assert len(order)==len(set(order))==1024
        assert hashlib.sha256(struct.pack('<1024q',*order)).hexdigest()==r['training_order_sha256']==c['training_order_sha256']
        assert r['training_tokens_sha256']==c['training_tokens_sha256']
        metrics=[json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines()]
        assert len(metrics)==r['steps']==512 and r['input_tokens']==524288 and r['final_mix']==1
        assert sha(folder/'metrics.jsonl')==r['metrics_sha256']
        for step,m in enumerate(metrics,1):
            assert m['step']==step
            mix=lambda n:min(1.,n/128) if case['method']=='gradual_k2' else 1.
            assert m['training_mix']==mix(step-1) and m['next_mix']==mix(step)
            scale=step/32 if step<=32 else .5*(1+math.cos(math.pi*((step-1)-32)/480))
            assert abs(m['lr']-2e-5*scale)<1e-15
            assert all(math.isfinite(m[k]) for k in ['lm_ce','grad_norm','lr','step_seconds']) and m['step_seconds']>0
        assert [p['step'] for p in r['validation_curve']]==[0,32,64,128,256,384,512]
        for p in r['validation_curve']:
            expected=min(1.,p['step']/128) if case['method']=='gradual_k2' else 1.
            assert p['mix']==expected and p['validation']['indices']==list(range(16))
        assert r['test']['indices']==list(range(80,144))
        for s in [p['validation'] for p in r['validation_curve']]+[r['test']]:
            assert len(s['indices'])==len(s['per_block_ce']) and all(math.isfinite(v) for v in s['per_block_ce'])
            assert abs(statistics.mean(s['per_block_ce'])-s['ce'])<1e-12
            assert abs(math.exp(s['ce'])-s['ppl'])<1e-10
        assert r['total_parameters']==c['total_parameters']==494054608
        assert r['trainable_parameters']==c['trainable_parameters']==44067840
        buffers=torch.load(folder/'final-prefix.pt',map_location='cpu',weights_only=True);expected_keys=set()
        for layer,(k,v) in enumerate(prefixes[cluster]):
            for name,expected in [('keys',k),('values',v)]:
                key=f'model.layers.{layer}.self_attn.frozen_sink_{name}';expected_keys.add(key)
                assert torch.equal(buffers[key],expected)
        assert set(buffers)==expected_keys
        assert sha(folder/'final-prefix.pt')==r['final_prefix_file_sha256']
        assert r['initial_prefix_sha256']==r['final_prefix_sha256']==identities[cluster]['prefix_tensor_sha256']
        assert abs(statistics.median(m['step_seconds'] for m in metrics[2:])-r['median_step_seconds'])<1e-12
        proof_path=root/'remote-proof.json'
        if not proof_path.exists():proof_missing.append(case['id'])
        else:
            proof=read(proof_path);key=folder.relative_to(root).as_posix()
            if key not in proof['cases']:proof_missing.append(case['id'])
            else:
                assert proof['assets']==identities[cluster]['assets'] and proof['source']==source_maps[cluster]
                actual=proof['cases'][key]
                assert actual['checkpoint']==r['checkpoint_sha256'] and actual['prefix']==r['final_prefix_file_sha256']
                assert actual['metrics']==r['metrics_sha256']
                assert actual['retrieval']==r['extra_evaluation']['retrieval_sha256']
                assert proof['training_tokens'][str(case['seed'])]==r['training_tokens_sha256']
        validate_weak_case(root,folder,r,c,case)
        rows.append(dict(cluster=cluster,case=case,test_ce=r['test']['ce'],test_ppl=r['test']['ppl'],
            median_step_seconds=r['median_step_seconds'],validation_curve=r['validation_curve'],
            peak_allocated_bytes=r['peak_allocated_bytes'],retrieval=read(folder/'retrieval.json')))
        steps_checked+=512
    status=dict(complete=not pending and not proof_missing,completed_verified_cases=len(rows),
        verified_updates=steps_checked,pending=pending,independent_proof_missing=proof_missing,results=rows,
        limitations='All12 cases on K80/PyTorch1.12; same reused corpus with fresh final blocks80..143. Synthetic retrieval requires near-copy qualification and does not establish long-context streaming.')
    name='independent-verification.json' if status['complete'] else 'partial-verification.json'
    (LOCAL/name).write_text(json.dumps(status,indent=2)+'\n')
    if status['complete']:finish_report(status,plan)
    print(json.dumps({k:v for k,v in status.items() if k!='results'},indent=2))
    return status


def validate_probe_result(result,probe,near_only=False):
    from weak_diffusion_probe import validate_probe,content_hash
    assert validate_probe(probe) and result['probe_sha256']==content_hash(probe)
    controls=['near'] if near_only else ['retrieval','near'];groups={g['id']:g for g in probe['groups']}
    assert len(result['rows'])==len(groups)*8*len(controls)
    seen=set()
    for row in result['rows']:
        key=(row['group'],row['truth'],row['control']);assert key not in seen;seen.add(key)
        assert row['group'] in groups and row['control'] in controls and 0<=row['truth']<8
        assert row['distance']==groups[row['group']]['distance']
        probs=row['candidate_log_probs'];assert len(probs)==8 and all(math.isfinite(x) for x in probs)
        assert abs(sum(math.exp(x) for x in probs)-1)<1e-5
        assert row['correct']==int(max(range(8),key=lambda i:probs[i])==row['truth'])
        assert math.isfinite(row['target_log_prob']) and row['target_log_prob']<=probs[row['truth']]+1e-5
    near=[x for x in result['rows'] if x['control']=='near'];accuracy=sum(x['correct'] for x in near)/len(near)
    assert abs(accuracy-result['near_accuracy'])<1e-12 and result['qualified']==(accuracy>=.75)
    if not near_only:
        for group in groups:
            rows=sorted([x for x in result['rows'] if x['group']==group and x['control']=='retrieval'],key=lambda x:x['truth'])
            missing=[x['candidate_log_probs'][x['truth']]-x['correct_logprob_gain_over_missing'] for x in rows]
            assert abs(sum(math.exp(x) for x in missing)-1)<1e-4
        for distance,summary in result['distance_results'].items():
            rows=[x for x in result['rows'] if x['control']=='retrieval' and x['distance']==int(distance)]
            assert len(rows)==summary['total']==16 and sum(x['correct'] for x in rows)==summary['correct']
            assert abs(summary['accuracy']-summary['correct']/16)<1e-12
            assert abs(summary['mean_correct_logprob_gain_over_missing']-statistics.mean(x['correct_logprob_gain_over_missing'] for x in rows))<1e-12


def validate_weak_case(root,folder,result,config,case):
    plan=read(root/'plan.json');identity=read(root/'identity.json');probe=read(root/'probe.json')
    from weak_diffusion_probe import content_hash
    assert content_hash(probe)==plan['probe_content_sha256']
    layers=result['layer_configuration'];assert layers==config['layer_configuration'] and len(layers)==24
    for i,item in enumerate(layers):
        assert item['layer']==i and item['mix']==1 and item['alpha']==case['alpha']
        assert item['sink_position_window']==124
        assert item['hops']==(case['hops'] if i in case['diffusion_layers'] else 1)
    assert case['sink_position_capacity']==128
    if case['hops']==2:assert abs(1-case['alpha']-case['eta'])<1e-12 and case['eta']==.1
    retrieval=read(folder/'retrieval.json');validate_probe_result(retrieval,probe)
    assert sha(folder/'retrieval.json')==result['extra_evaluation']['retrieval_sha256']
    assert result['extra_evaluation']['probe_content_sha256']==content_hash(probe)
    assert result['extra_evaluation']['retrieval_qualified']==retrieval['qualified']
    assert result['extra_evaluation']['near_accuracy']==retrieval['near_accuracy']
    diagnostic=read(root/'diagnostics.json');qualification=read(root/'probe-qualification.json')
    assert sha(root/'diagnostics.json')==identity['weak_gate']['diagnostic_sha256']
    assert sha(root/'probe-qualification.json')==identity['weak_gate']['probe_qualification_sha256']
    validate_probe_result(qualification,probe,near_only=True)
    assert identity['weak_gate']['probe_qualified']==qualification['qualified']
    records=diagnostic['records'];assert len(records)==48
    assert {(r['block'],r['layer']) for r in records}=={(b,l) for b in [0,1] for l in range(24)}
    for record in records:
        assert record['physical_window']==124
        stats=record['statistics'];assert stats['eligible_queries']==388
        for name,values in stats.items():
            if name.endswith('_by_head'):
                assert len(values)==14 and all(math.isfinite(v) for v in values)
                if name=='remote_mass_by_head':assert all(-1e-6<=v<=1+1e-6 for v in values)
        changes=stats['projected_update_changes'];assert [c['eta'] for c in changes]==[.05,.1,.25]
        assert all(math.isfinite(c['relative_rms']) for c in changes)
    base=diagnostic['baseline'];assert abs(statistics.mean(base['per_block_ce'])-base['ce'])<1e-12
    assert [r['layer'] for r in diagnostic['single_layer_ablations']]==list(range(24))
    for row in diagnostic['single_layer_ablations']+diagnostic['eta_sweep']:
        score=row['validation'];assert score['indices']==[0,1]
        assert abs(statistics.mean(score['per_block_ce'])-score['ce'])<1e-12
        assert abs(row['ce_change']-(score['ce']-base['ce']))<1e-12


def finish_report(status,plan):
    rows=status['results'];by={(r['case']['method'],r['case']['seed']):r for r in rows}
    lines=['# Weak frozen-KV diffusion — independently verified results','',
        'Twelve fixed512-update trials, three paired training-order seeds, all on Bibalex K80/FP32. All methods share the same frozen nonzero KV and fixed virtual-query coordinate policy. No new learnable parameters. Fresh test blocks80..143; same previously inspected WikiText corpus.','',
        '| Method | Mean test CE | PPL from mean CE | Paired CE changes versus ordinary SWA | Near-copy accuracy range |',
        '|---|---:|---:|---|---|']
    for method in plan['methods']:
        group=[by[method,s] for s in plan['seeds']];ce=statistics.mean(r['test_ce'] for r in group)
        changes=[r['test_ce']-by['frozen_swa',r['case']['seed']]['test_ce'] for r in group]
        near=[r['retrieval']['near_accuracy'] for r in group]
        lines.append(f'| {method} | {ce:.5f} | {math.exp(ce):.3f} | '+', '.join(f'{x:+.5f}' for x in changes)+f' | {min(near):.3f}–{max(near):.3f} |')
    lines+=['','Positive CE change is worse. Three seeds do not establish broad significance or convergence. Layer-selective propagation does not restrict attention-projection training; every arm trains the same44,067,840 parameters.','',
        '## Counterfactual retrieval','',
        'Eight color choices, two paired backgrounds per distance,80 retrieval and80 near-copy records per model, plus10 missing-input evaluations. Distances beyond a single-layer window are not beyond the whole24-layer model receptive field. Interpret capability only when the relevant compared models meet near-copy accuracy>=0.75. No benchmark-specific training or test-driven selection.','',
        '| Method | Distance | Mean choice accuracy | Mean correct candidate log-prob gain over missing | All seeds qualified |',
        '|---|---:|---:|---:|---|']
    for method in plan['methods']:
        group=[by[method,s] for s in plan['seeds']]
        for distance in [64,120,160,240,320]:
            items=[r['retrieval']['distance_results'][str(distance)] for r in group]
            lines.append(f'| {method} | {distance} | {statistics.mean(x["accuracy"] for x in items):.4f} | {statistics.mean(x["mean_correct_logprob_gain_over_missing"] for x in items):+.4f} | {all(r["retrieval"]["qualified"] for r in group)} |')
    lines+=['','## Paired final comparisons','',
        'Each difference uses the same seed and test blocks; negative CE or PPL change favors the first method. PPL percentages are computed from paired CE differences, then averaged.','',
        '| First method | Reference | Mean CE change | CE changes by seed1729/2718/3141 | Mean paired PPL change |',
        '|---|---|---:|---|---:|']
    for method,reference in [('weak_all','frozen_swa'),('weak_every4','frozen_swa'),('weak_all','frozen_wide_swa'),('weak_every4','frozen_wide_swa'),('weak_every4','weak_all')]:
        changes=[by[method,s]['test_ce']-by[reference,s]['test_ce'] for s in plan['seeds']]
        lines.append(f'| {method} | {reference} | {statistics.mean(changes):+.6f} | '+', '.join(f'{x:+.6f}' for x in changes)+f' | {statistics.mean(math.expm1(x)*100 for x in changes):+.3f}% |')
    lines+=['','## Per-seed language-model results','',
        '| Seed | Method | Test CE | Test PPL | Median update seconds | Peak allocated GiB |',
        '|---:|---|---:|---:|---:|---:|']
    for seed in plan['seeds']:
        for method in plan['methods']:
            r=by[method,seed]
            lines.append(f'| {seed} | {method} | {r["test_ce"]:.6f} | {r["test_ppl"]:.4f} | {r["median_step_seconds"]:.3f} | {r["peak_allocated_bytes"]/2**30:.3f} |')
    diagnostic=read(LOCAL/'evidence/bibalex/diagnostics.json')
    lines+=['','## Initial operator diagnostics','',
        'On baseline hidden states only; these descriptive diagnostics do not identify the cause of any trained-model difference. Values below average the two fixed validation blocks and all heads.','',
        '| Layer | Conditional two-hop mass beyond original window | Two-hop/one-hop RMS | Centered variance ratio |','|---|---:|---:|---:|']
    for layer in range(24):
        group=[r['statistics'] for r in diagnostic['records'] if r['layer']==layer]
        values=[statistics.mean(v for row in group for v in row[key]) for key in ['remote_mass_by_head','rms_ratio_by_head','centered_variance_ratio_by_head']]
        lines.append(f'| {layer+1} | {values[0]:.4f} | {values[1]:.4f} | {values[2]:.4f} |')
    lines+=['','The wide arm pins virtual-query positions to the SAME narrow-window policy. Earlier wide-arm results coupled this coordinate policy with physical width and are not direct isolated-width replications.','',
        '## Verification and limits','',
        'Independently checked6144 update/LR/mixture records, layer selections/alpha/coordinate configuration, common parameter counts, exact final prefix buffers, source/model/data and checkpoint hashes, paired actual training-token hashes, finite LM/control/retrieval outputs and arithmetic. Probe templates satisfy single-source-token counterfactual isolation. Full model token logits were not independently replayed. Diagnostics use tested dense arithmetic but raw all-layer probability tensors are not archived for independent replay.','',
        'Timings and peak allocations are descriptive of this implementation and include validation/final evaluation after reset; no isolated attention-kernel or production-serving speed claim. Sources and failed attempts are preserved. Underlying validation and retrieval rows are in compact evidence.']
    (LOCAL/'FINAL-RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with (LOCAL/'validation-curves.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['seed','method','step','validation_ce'])
        for row in rows:
            for point in row['validation_curve']:writer.writerow([row['case']['seed'],row['case']['method'],point['step'],point['validation']['ce']])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--collect',action='store_true');p.add_argument('--proof',action='store_true');a=p.parse_args()
    if a.collect:
        failures=collect(a.proof)
        if failures:print('COLLECTION_ERRORS',json.dumps(failures))
    verify()


