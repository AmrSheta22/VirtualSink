"""Collect compact dual-cluster evidence and independently verify completed cases.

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
LOCAL=REPO/'artifacts/swa-diffusion-warmstart-20261104-r1'
BIB='/cluster/users/alex116u1/data/swa-diffusion-warmstart-20261104-r1'
MOH='/nfs/slurm/alex005/VirtualSink/experiments/swa-diffusion-warmstart-20261104-r1-mohesr'
ENV={'bibalex':'/cluster/users/alex116u1/data/phase3-k80-20260909/environment/bin/python',
     'mohesr':'/nfs/slurm/alex005/VirtualSink/venv-modern/bin/python'}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())


def collect(proof):
    from bibalex_remote import connect as bib_connect
    from deploy_mohesr_full512 import connect as host_connect
    plan=read(LOCAL/'plan.json');assigned=read(LOCAL/'mohesr/assignment.json')['indices']
    errors={}
    for cluster,root in [('bibalex',BIB),('mohesr',MOH)]:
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
                for name in ['plan.json','identity.json','source-sha256.json','frozen-prefix.pt','jobs.tsv']:fetch(name)
                for index,case in enumerate(plan['cases']):
                    if (index in assigned)!=(cluster=='mohesr'):continue
                    base='results/'+case['id']
                    try:attempts=s.listdir(root+'/'+base)
                    except FileNotFoundError:continue
                    for attempt in attempts:
                        if not re.fullmatch(r'attempt-\d+',attempt):continue
                        folder=base+'/'+attempt
                        available=s.listdir(root+'/'+folder)
                        for name in ['config.json','progress.json','metrics.jsonl','validation.json','complete.json','FAILED.json','final-prefix.pt']:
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
 proof['cases'][str(p.parent.relative_to(r))]={'checkpoint':digest(p.parent/'checkpoint.pt'),'prefix':digest(p.parent/'final-prefix.pt'),'metrics':digest(p.parent/'metrics.jsonl')}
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
    plan=read(LOCAL/'plan.json');assigned=read(LOCAL/'mohesr/assignment.json')['indices']
    rows=[];pending=[];proof_missing=[];errors=[];steps_checked=0
    identities={};source_maps={};plans={};prefixes={}
    for cluster in ['bibalex','mohesr']:
        root=LOCAL/'evidence'/cluster
        if not (root/'identity.json').exists():continue
        identities[cluster]=read(root/'identity.json');source_maps[cluster]=read(root/'source-sha256.json');plans[cluster]=read(root/'plan.json')
        prefixes[cluster]=torch.load(root/'frozen-prefix.pt',map_location='cpu',weights_only=True)
        h=hashlib.sha256()
        for k,v in prefixes[cluster]:h.update(k.numpy().tobytes());h.update(v.numpy().tobytes())
        assert h.hexdigest()==identities[cluster]['prefix_tensor_sha256']
        assert sha(root/'frozen-prefix.pt')==identities[cluster]['prefix_file_sha256']
        assert identities[cluster]['warmstart_gate']['mix0_bitwise_equal'] and identities[cluster]['gate']['passed']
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
        assert r['test']['indices']==list(range(16,80))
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
                assert proof['training_tokens'][str(case['seed'])]==r['training_tokens_sha256']
        rows.append(dict(cluster=cluster,case=case,test_ce=r['test']['ce'],test_ppl=r['test']['ppl'],
            median_step_seconds=r['median_step_seconds'],validation_curve=r['validation_curve'],
            peak_allocated_bytes=r['peak_allocated_bytes']))
        steps_checked+=512
    status=dict(complete=not pending and not proof_missing,completed_verified_cases=len(rows),
        verified_updates=steps_checked,pending=pending,independent_proof_missing=proof_missing,results=rows,
        limitations='Paired effects within seed/cluster; hardware and runtime differ. Reset blocks, same inspected WikiText corpus, no streaming/retrieval or isolated speed claim.')
    name='independent-verification.json' if status['complete'] else 'partial-verification.json'
    (LOCAL/name).write_text(json.dumps(status,indent=2)+'\n')
    if status['complete']:finish_report(status,plan)
    print(json.dumps({k:v for k,v in status.items() if k!='results'},indent=2))
    return status


def finish_report(status,plan):
    rows=status['results'];by_case={(r['case']['method'],r['case']['seed']):r for r in rows}
    labels={'frozen_swa':'Frozen KV SWA','frozen_wide_swa':'Wide frozen KV SWA',
            'abrupt_k2':'Abrupt K2','gradual_k2':'Gradual K2'}
    lines=['# Frozen-KV diffusion warm-start — verified results','',
        'Twelve fixed-budget cases completed: four methods x three data-order seeds,512 updates and524288 input tokens each (6291456 total). All use the exact same captured nonzero frozen KV. Seed1729 ran on Bibalex K80/PyTorch1.12.1; seeds2718/3141 ran on MOHESR A100-MIG/PyTorch2.6.0. Compare methods within each seed; runtime/hardware dependence is confounded with seed, and raw timing must remain separate.','',
        '| Method | Mean test CE | PPL from mean CE | CE change seed1729 (K80) | CE change seed2718 (A100) | CE change seed3141 (A100) |',
        '|---|---:|---:|---:|---:|---:|']
    for method in plan['methods']:
        group=[by_case[method,seed] for seed in plan['seeds']]
        ce=statistics.mean(r['test_ce'] for r in group)
        differences=[r['test_ce']-by_case['frozen_swa',r['case']['seed']]['test_ce'] for r in group]
        lines.append('| '+labels[method]+f' | {ce:.5f} | {math.exp(ce):.3f} | '+' | '.join(f'{d:+.5f}' for d in differences)+' |')
    differences=[by_case['gradual_k2',s]['test_ce']-by_case['abrupt_k2',s]['test_ce'] for s in plan['seeds']]
    lines += ['', 'Positive CE changes are worse. Gradual minus abrupt K2 CE by seed1729/2718/3141: '+', '.join(f'{v:+.5f}' for v in differences)+'.', '',
        'These fixed final-step comparisons do not establish convergence or broad statistical significance. Validation was used only at frozen milestones, without choosing a best checkpoint. All final diffusion mixtures are1. Test blocks16..79 are disjoint from the pilot blocks0..15, but belong to the same previously inspected WikiText corpus. This is a reset packed-block adaptation experiment, not streaming or long-range retrieval validation.','',
        '## Learning curves','',
        'validation-curves.csv contains every per-seed/per-method validation point (0,32,64,128,256,384,512), with the actual scheduled mixture. Gradual training begins at0 and uses full diffusion for updates129..512. Frozen values contribute once at readout throughout.','',
        '## Resources','', '| Method | K80 median update s | A100-MIG mean median update s | Peak allocated MiB range |',
        '|---|---:|---:|---:|']
    for method in plan['methods']:
        group=[r for r in rows if r['case']['method']==method]
        k80=by_case[method,1729]['median_step_seconds']
        a100=statistics.mean(by_case[method,s]['median_step_seconds'] for s in [2718,3141])
        peaks=[r['peak_allocated_bytes']/1048576 for r in group]
        lines.append(f'| {labels[method]} | {k80:.3f} | {a100:.3f} | {min(peaks):.1f}–{max(peaks):.1f} |')
    lines += ['', 'Step times exclude metric I/O and the first two updates; they are not isolated attention-kernel benchmarks. Peaks span training plus periodic/final evaluation after the initial reset, not just attention activations. Different GPU/runtime numbers cannot be interpreted as an architectural speedup.','',
        '## Independent verification','',
        'Checked all12 identities,6144 consecutive updates, exact per-update mixture/LR schedules, paired data-order and independently reconstructed actual token-byte hashes, common scientific-plan fields and source-file bytes, pinned model/data files, finite per-block losses, CE/PPL and timing arithmetic, identical parameter counts, runtime-reported prefix hashes, and bitwise equality of separately saved final prefix buffers to the canonical captured tensors. Independently hashed final checkpoints on their remote hosts; giant model/optimizer files were not downloaded. File-backed proof and compact evidence are preserved alongside independent-verification.json.','',
        'The eight MOH cases were removed from Bibalex while still unstarted. No scientific case was duplicated. The original Bibalex-only reporter may show eight missing after migration; the dual-cluster assignment and verification are authoritative. The model/data/prefix and scientific configuration match; directory paths, one additional preflight helper, PyTorch/CUDA runtime and hardware differ.']
    with (LOCAL/'validation-curves.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['cluster','seed','method','step','mixture','validation_ce'])
        for row in rows:
            for point in row['validation_curve']:
                writer.writerow([row['cluster'],row['case']['seed'],row['case']['method'],point['step'],point['mix'],point['validation']['ce']])
    (LOCAL/'FINAL-RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--collect',action='store_true');p.add_argument('--proof',action='store_true');a=p.parse_args()
    if a.collect:
        failures=collect(a.proof)
        if failures:print('COLLECTION_ERRORS',json.dumps(failures))
    verify()
