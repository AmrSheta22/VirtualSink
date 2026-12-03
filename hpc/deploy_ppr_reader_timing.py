"""Immutable B/D timing release, one bounded unrestricted node-local job."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import tarfile

import deploy_ppr_node_local as base
BASE_BATCH=base.batch
ROOT=base.ROOT
NAME='ppr-reader-timing-20261112-bibalex-r1'
LOCAL=ROOT/'artifacts'/NAME
BUILD='/tmp/alex116u1-ppr-timing-r1-build'
PREVIOUS=ROOT/'artifacts/ppr-reader-competence-20261111-bibalex-r1'
REPLACE=['hpc/ppr_sparse_reader.py','hpc/run_ppr_swa_reader.py']
EXTRA=['hpc/ppr_reader_timing.py','hpc/run_ppr_reader_timing.py','hpc/deploy_ppr_reader_timing.py',
       'hpc/verify_ppr_reader_timing.py','hpc/collect_ppr_reader_timing.py','hpc/ppr_node_delivery.py',
       'tests/test_ppr_reader_timing.py','docs/ppr-reader-timing-protocol-20261112.md']


def configure():base.LOCAL=LOCAL;base.BUILD=BUILD;base.NAME=NAME


def freeze():
    if (LOCAL/'protocol.json').exists():return
    LOCAL.mkdir(exist_ok=True)
    plan=json.loads((PREVIOUS/'protocol.json').read_text());expected=json.loads((PREVIOUS/'source-sha256.json').read_text())
    study=PREVIOUS/'node-results/study';scores=study/'results/scores.jsonl';verification=json.loads((PREVIOUS/'CLIENT-VERIFICATION.json').read_text())
    if not verification['passed'] or base.sha(scores)!=verification['scores_sha256']:raise ValueError('upper reference no longer verified')
    changes={
        'hpc/ppr_sparse_reader.py':[
            ('    first_layer:int=16\n','    first_layer:int=16\n    last_layer:int=24\n'),
            ("if bool(target.all()) and a.layer_idx>=state.first_layer and state.arm!='local':",
             "if bool(target.all()) and state.first_layer<=a.layer_idx<state.last_layer and state.arm!='local':")],
        'hpc/run_ppr_swa_reader.py':[
            ("expected=8*(cell['length']-cell['query_start']) if arm!='local' else 0",
             "expected=(state.last_layer-state.first_layer)*(cell['length']-cell['query_start']) if arm!='local' else 0"),
            ("if any(t['selections'] and t['layer']<16 for t in state.traces):",
             "if any(t['selections'] and not state.first_layer<=t['layer']<state.last_layer for t in state.traces):")]}
    if set(EXTRA)&set(expected):raise ValueError('unexpected extra source replacement')
    hashes=dict(expected);hashes.update({p:base.sha(ROOT/p) for p in EXTRA+REPLACE})
    with tarfile.open(PREVIOUS/'release.tar.gz') as source,tarfile.open(LOCAL/'release.tar.gz','w:gz') as target:
        for member in source.getmembers():
            if not member.isfile() or member.name not in expected:raise ValueError('unexpected old source')
            value=source.extractfile(member).read()
            if hashlib.sha256(value).hexdigest()!=expected[member.name]:raise ValueError('old source changed')
            if member.name in REPLACE:
                text=value.decode().replace('\r\n','\n')
                for before,after in changes[member.name]:
                    if text.count(before)!=1:raise ValueError('unexpected old schedule expression')
                    text=text.replace(before,after)
                if text!=(ROOT/member.name).read_text(encoding='utf-8'):raise ValueError('unrelated scientific source change')
                legacy='upper-reader.py' if member.name.endswith('ppr_sparse_reader.py') else 'upper-scorer.py'
                (LOCAL/legacy).write_bytes(value);continue
            target.addfile(member,source.extractfile(member))
        for p in EXTRA+REPLACE:target.add(ROOT/p,arcname=p)
    raw=[s for s in scores.read_text().splitlines() if json.loads(s)['condition'] in ('B','D')]
    if len(raw)!=96:raise ValueError('upper B/D reference incomplete')
    (LOCAL/'upper-BD.jsonl').write_text(''.join(s+'\n' for s in raw))
    for original,target in [('cpu-reference.npz','upper-reference.npz'),('cpu-reference.json','upper-reference.json')]:
        (LOCAL/target).write_bytes((study/original).read_bytes())
    provenance=dict(original_scores_sha256=base.sha(scores),original_protocol_sha256=base.sha(study/'protocol.json'),
        original_canonical_protocol_sha256=base.sha(PREVIOUS/'protocol.json'),original_source_manifest_sha256=base.sha(study/'source-sha256.json'),
        client_verification=verification,model_identity=json.loads((study/'model-identity.json').read_text()),
        original_complete=json.loads((study/'results/complete.json').read_text()),
        original_job=273683,baseline_filter="condition in ('B','D'); raw records unchanged",new_scientific_evaluations=96)
    (LOCAL/'upper-provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    inputs=['upper-BD.jsonl','upper-reference.npz','upper-reference.json','upper-reader.py','upper-scorer.py','upper-provenance.json']
    plan.update(version=NAME,registered_utc=datetime.now(timezone.utc).isoformat(),
        canonical_predecessor_sha256=base.sha(PREVIOUS/'protocol.json'),scientific_protocol_sha256=base.sha(ROOT/'docs/ppr-reader-timing-protocol-20261112.md'),
        conditions=['B','D'],cases_per_arm=96,cases_per_condition=48,total_rows=96,new_rows=96,reused_upper_rows=96,
        remote_layers=list(range(8,16)),reused_remote_layers=list(range(16,24)),
        primary='middle-B minus reused upper-B normalized generated whole-answer accuracy',
        secondary=['middle-D minus upper-D','D-B under each schedule','change in D-B gap','all families and both orders'],
        prior_campaign_gpu_seconds=19456,total_allocation_cap_seconds=3450,gpu_budget_seconds=3150,
        execution_recovery=dict(no_budget_reset=True,automatic_additional_allocations=0,remaining_original_diagnostic_seconds=3459,
            prior_bibalex_jobs=[273478,273479,273482,273552,273683],prior_allocation_seconds=[326,661,172,1950,4232],unverified_mohesr_job=14479),
        timing_inputs={name:base.sha(LOCAL/name) for name in inputs},
        source_change_scope='Only exclusive last-layer boundary and schedule-dependent scorer checks; old reader/scorer bytes archived as timing inputs',
        context='Exactly the same SWA-only prefill as reused upper rows; every cache hash must match',
        interpretation='Earlier exposure tests integration opportunity; no sink or PPR attribution, no unique positional inference',
        stopping='96 new rows, hard allocation limit, or integrity/execution error; no outcome-based stopping')
    plan.pop('historical_oracle_sha256',None)
    (LOCAL/'protocol.json').write_text(json.dumps(plan,indent=2)+'\n');(LOCAL/'source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print('TIMING_PROTOCOL_FROZEN',NAME,flush=True)


def prepare():
    freeze();c=base.connection()
    try:
        base.command(c,f'mkdir -p {BUILD}/study/evidence/readout\nln -s /tmp/alex116u1-ppr-r4-build/runtime.tar {BUILD}/runtime.tar\ncp /tmp/alex116u1-ppr-r4-build/runtime.json {BUILD}/runtime.json')
        with c.open_sftp() as s:
            for source,target in [('protocol.json','canonical-protocol.json'),('source-sha256.json','source-sha256.json'),('release.tar.gz','release.tar.gz')]:
                s.put(str(LOCAL/source),BUILD+'/study/'+target)
            plan=json.loads((LOCAL/'protocol.json').read_text())
            for name in plan['timing_inputs']:s.put(str(LOCAL/name),BUILD+'/study/'+name)
            parent=ROOT/'artifacts/ppr-clean-readout-20261106-r1'
            for name in plan['parent_hashes']:s.put(str(parent/name),BUILD+'/study/evidence/readout/'+name)
            s.put(str(ROOT/'hpc/prepare_ppr_node_experiment.py'),BUILD+'/prepare_experiment.py')
        print(base.command(c,f'/usr/bin/python3.9 -u {BUILD}/prepare_experiment.py --build {BUILD}',stream=True))
        with c.open_sftp() as s:
            for name in ('experiment.json','runtime.json'):s.get(BUILD+'/'+name,str(LOCAL/name))
    finally:c.close()


def batch():
    BASE_BATCH();path=LOCAL/'run-node-local.sh';text=path.read_text()
    text=text.replace('--job-name=ppr_reader_local','--job-name=oracle_timing').replace('--time=02:40:00','--time=00:57:30')
    text=text.replace('python -u -m pytest -q tests/test_ppr_bibalex_port.py',
        'python -u -m pytest -q tests/test_ppr_bibalex_port.py tests/test_ppr_reader_factorial.py tests/test_ppr_reader_timing.py')
    text=text.replace('hpc/ppr_bibalex_port.py reference --root','hpc/run_ppr_reader_timing.py reference --root')
    text=text.replace('hpc/ppr_bibalex_port.py run --root','hpc/run_ppr_reader_timing.py run --root')
    text=text.replace('frozen three-arm evaluation','frozen 96-case oracle timing evaluation')
    unpack='tar -xf "$stage/experiment.tar" -C "$stage"'
    text=text.replace(unpack,unpack+'\nrm -f "$stage/runtime.tar" "$stage/experiment.tar"')
    if 'hpc/ppr_bibalex_port.py run' in text or '--time=00:57:30' not in text:raise ValueError('wrong timing worker or budget')
    path.write_bytes(text.encode())


def deliver():
    c=base.connection();job=base.job_id()
    try:
        with c.open_sftp() as s:
            s.put(str(ROOT/'hpc/ppr_node_return.py'),BUILD+'/return.py')
            s.put(str(ROOT/'hpc/ppr_node_delivery.py'),BUILD+'/delivery.py')
        print(base.command(c,f'nohup /usr/bin/python3.9 -u {BUILD}/delivery.py --job {job} --build {BUILD} > {BUILD}/delivery.log 2>&1 < /dev/null &'))
        print('ALLOCATION_AWARE_TRANSPORT_STARTED',job,flush=True)
    finally:c.close()


def submit():
    original=base.batch;base.batch=batch
    try:base.submit()
    finally:base.batch=original
    deliver()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('freeze','prepare','submit','deliver','status','collect'));a=p.parse_args();configure()
    if a.action=='status':base.status()
    elif a.action=='collect':
        from collect_ppr_reader_timing import collect
        collect()
    else:globals()[a.action]()
