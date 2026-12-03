"""Remove historical exclusions only after both physical GPUs pass a fresh probe."""
import json,shlex
from bibalex_remote import connect
from deploy_kv_slots import ROOT,REPO


def main():
    script='''import json,subprocess,datetime,hashlib
from pathlib import Path
r=Path(ROOT);health=r/'allocation/idle-node-health-20261112';jobs=json.loads((health/'jobs.json').read_text());healthy=[]
for node,job in jobs.items():
 rows=[json.loads(f.read_text()) for f in health.glob('passed-'+job+'-*.json')]
 proof=[json.loads(f.read_text()) for f in (r/'allocation/observations').glob('health-*-'+job+'-*.json')]
 raw=subprocess.check_output(['sacct','-n','-P','-j',job,'--format=JobIDRaw,State,ExitCode'],text=True)
 terminal=[line.split('|') for line in raw.splitlines() if line.split('|')[0]==job]
 if len(rows)==2 and len(proof)==2 and len({x['gpu_uuid'] for x in proof})==2 and terminal and terminal[0][1]=='COMPLETED' and terminal[0][2]=='0:0':
  assert all(x['matrix_and_1153token_frozen_model_finite'] for x in rows);healthy.append(node)
assert healthy,'No node has yet passed both GPUs and completed its probe'
excluded=sorted(set(['comp001','comp004','comp005','comp007','comp008','comp012','comp013','comp014','comp015','comp016'])-set(healthy))
record={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'healthy':healthy,'excluded':excluded,'changes':{},'source_sha256':hashlib.sha256((r/'source-sha256.json').read_bytes()).hexdigest(),'scientific_settings_changed':False}
study=dict(x.split() for x in (r/'jobs.tsv').read_text().splitlines())
for name in ['pair4','pair8','dev','test']:
 job=study[name];before=subprocess.check_output(['scontrol','show','job','-o',job],text=True)
 if 'JobState=PENDING' not in before:record['changes'][name]={'skipped_state':before};continue
 subprocess.run(['scontrol','update','JobId='+job,'ExcNodeList='+','.join(excluded)],check=True)
 after=subprocess.check_output(['scontrol','show','job','-o',job],text=True)
 record['changes'][name]={'job':job,'before':before,'after':after}
path=health/('admission-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json');path.write_text(json.dumps(record,indent=2))
print(json.dumps(record))
'''.replace('ROOT',repr(ROOT))
    c=connect()
    try:
        _,o,e=c.exec_command('python -c '+shlex.quote(script));raw=o.read().decode();error=e.read().decode();assert o.channel.recv_exit_status()==0,error
        result=json.loads(raw);local=REPO/'artifacts'/ROOT.rsplit('/',1)[1]/'idle-node-health';local.mkdir(parents=True,exist_ok=True)
        (local/'latest-admission.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result,indent=2))
    finally:c.close()


if __name__=='__main__':main()
