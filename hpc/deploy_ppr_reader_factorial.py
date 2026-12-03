"""Freeze and launch one bounded node-local reader competence diagnostic."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shlex
import tarfile

import deploy_ppr_node_local as base
BASE_BATCH=base.batch

ROOT=base.ROOT
NAME='ppr-reader-competence-20261111-bibalex-r1'
LOCAL=ROOT/'artifacts'/NAME
BUILD='/tmp/alex116u1-ppr-competence-r1-build'
PREVIOUS=ROOT/'artifacts/ppr-swa-reader-20261110-bibalex-r5'
EXTRA=['hpc/ppr_reader_factorial.py','hpc/run_ppr_reader_factorial.py','tests/test_ppr_reader_factorial.py',
       'hpc/deploy_ppr_reader_factorial.py','hpc/ppr_node_return.py','hpc/collect_ppr_reader_factorial.py',
       'hpc/verify_ppr_reader_factorial.py','docs/ppr-reader-competence-protocol-20261111.md']


def configure():base.NAME=NAME;base.LOCAL=LOCAL;base.BUILD=BUILD


def freeze():
    if (LOCAL/'protocol.json').exists():return
    LOCAL.mkdir(exist_ok=True)
    plan=json.loads((PREVIOUS/'protocol.json').read_text());expected=json.loads((PREVIOUS/'source-sha256.json').read_text())
    if set(EXTRA)&set(expected):raise ValueError('new release unexpectedly replaces inherited scientific source')
    hashes=dict(expected);hashes.update({p:base.sha(ROOT/p) for p in EXTRA})
    with tarfile.open(PREVIOUS/'release.tar.gz') as source,tarfile.open(LOCAL/'release.tar.gz','w:gz') as target:
        for member in source.getmembers():
            if not member.isfile() or member.name not in expected:raise ValueError('unexpected source')
            value=source.extractfile(member).read()
            import hashlib
            if hashlib.sha256(value).hexdigest()!=expected[member.name]:raise ValueError('previous source changed')
            target.addfile(member,source.extractfile(member))
        for p in EXTRA:target.add(ROOT/p,arcname=p)
    rows=[json.loads(s) for s in (PREVIOUS/'node-results/study/results/scores.jsonl').read_text().splitlines()]
    rows=[r for r in rows if r['arm']=='oracle']
    if len(rows)!=48:raise ValueError('historical oracle incomplete')
    (LOCAL/'historical-oracle.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows))
    plan.update(version=NAME,registered_utc=datetime.now(timezone.utc).isoformat(),
        canonical_predecessor_sha256=base.sha(PREVIOUS/'protocol.json'),
        scientific_protocol_sha256=base.sha(ROOT/'docs/ppr-reader-competence-protocol-20261111.md'),
        arms=['oracle'],conditions=['A','B','C','D'],cases_per_arm=192,cases_per_condition=48,total_rows=192,
        primary='B minus A generated whole-answer accuracy',direct='Not run in this reader diagnostic',
        context='SWA + unchanged frozen sinks. Separate causal prefill for each changed prompt; no cross-condition cache reuse.',
        prior_campaign_gpu_seconds=15224,total_allocation_cap_seconds=7680,gpu_budget_seconds=7380,
        maximum_execution_recoveries=0,execution_recovery=dict(no_budget_reset=True,automatic_additional_allocations=0,
            prior_bibalex_jobs=[273478,273479,273482,273552],prior_allocation_seconds=[326,661,172,1950],
            remaining_original_diagnostic_seconds=7691,unverified_mohesr_job=14479),
        historical_oracle_sha256=base.sha(LOCAL/'historical-oracle.jsonl'),
        independent_units='12 backgrounds; labels/orders/forwards are not replications; one checkpoint',
        secondary=['C-A','D-A','D-B','D-C','D-B-C+A interaction'],
        interpretation='B improves: corrected-prompt direct/oracle next. D improves/B fails: remote reader interface. D fails: local one-hop then two-hop. Color-only leaves phrase/code unresolved.',
        near_copy_scope='Capability control with duplicate evidence; not pure position',
        stopping='192 outcomes, hard allocation limit, or execution/identity/visibility/replay error; no accuracy-based stop')
    (LOCAL/'protocol.json').write_text(json.dumps(plan,indent=2)+'\n')
    (LOCAL/'source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print('FACTORIAL_FROZEN',NAME,flush=True)


def prepare():
    freeze();c=base.connection()
    try:
        base.command(c,f'mkdir -p {BUILD}/study/evidence/readout\nln -s /tmp/alex116u1-ppr-r4-build/runtime.tar {BUILD}/runtime.tar\ncp /tmp/alex116u1-ppr-r4-build/runtime.json {BUILD}/runtime.json')
        with c.open_sftp() as s:
            for source,target in [('protocol.json','canonical-protocol.json'),('source-sha256.json','source-sha256.json'),
                                  ('release.tar.gz','release.tar.gz'),('historical-oracle.jsonl','historical-oracle.jsonl')]:
                s.put(str(LOCAL/source),BUILD+'/study/'+target)
            parent=ROOT/'artifacts/ppr-clean-readout-20261106-r1'
            for name in json.loads((LOCAL/'protocol.json').read_text())['parent_hashes']:
                s.put(str(parent/name),BUILD+'/study/evidence/readout/'+name)
            s.put(str(ROOT/'hpc/prepare_ppr_node_experiment.py'),BUILD+'/prepare_experiment.py')
        print(base.command(c,f'/usr/bin/python3.9 -u {BUILD}/prepare_experiment.py --build {BUILD}',stream=True))
        with c.open_sftp() as s:
            for name in ('experiment.json','runtime.json'):s.get(BUILD+'/'+name,str(LOCAL/name))
    finally:c.close()


def batch():
    BASE_BATCH();path=LOCAL/'run-node-local.sh';text=path.read_text()
    text=text.replace('--job-name=ppr_reader_local','--job-name=reader_factorial').replace('--time=02:40:00','--time=02:08:00')
    text=text.replace('python -u -m pytest -q tests/test_ppr_bibalex_port.py',
                      'python -u -m pytest -q tests/test_ppr_bibalex_port.py tests/test_ppr_reader_factorial.py')
    text=text.replace('frozen three-arm evaluation','frozen four-condition reader factorial')
    text=text.replace('python -u hpc/ppr_bibalex_port.py run --root', 'python -u hpc/run_ppr_reader_factorial.py --root')
    # Release payload pages once checked and unpacked; canonical tar files remain
    # on login-local disk. This is identical to the successful r5 operational fix.
    unpack='tar -xf "$stage/experiment.tar" -C "$stage"'
    text=text.replace(unpack,unpack+'\nrm -f "$stage/runtime.tar" "$stage/experiment.tar"')
    if 'ppr_bibalex_port.py run' in text or '--time=02:08:00' not in text:raise ValueError('wrong worker/budget')
    path.write_bytes(text.encode())


def submit():
    original=base.batch;base.batch=batch
    try:base.submit()
    finally:base.batch=original


def return_transport():
    c=base.connection();job=base.job_id()
    try:
        with c.open_sftp() as s:s.put(str(ROOT/'hpc/ppr_node_return.py'),BUILD+'/return.py')
        script=f'nohup /usr/bin/python3.9 -u {BUILD}/return.py --job {job} --directory {BUILD} > {BUILD}/return-{job}.log 2>&1 < /dev/null &'
        print(base.command(c,script));print('RETURN_TRANSPORT_STARTED',job,flush=True)
    finally:c.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('freeze','prepare','submit','push','status','return_transport','collect'))
    a=p.parse_args();configure()
    if a.action in ('push','status'):getattr(base,a.action)()
    elif a.action=='collect':
        from collect_ppr_reader_factorial import collect
        collect()
    else:globals()[a.action]()
