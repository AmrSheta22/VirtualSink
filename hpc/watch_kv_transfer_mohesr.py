"""One foreground check loop for this task, not a recurring scheduler."""
import json,shlex,sys,time
from deploy_mohesr_full512 import command
from stage_kv_transfer_mohesr import ROOT,LOCAL,REPO,connect

def main():
    while not (LOCAL/'jobs.tsv').exists():time.sleep(10)
    c=connect('hpclogin.mohesr.gov.eg','alex005','private_mohesr','known_hosts_mohesr',(REPO/'server_access/password_mohesr.txt').read_text().strip());c.get_transport().set_keepalive(15)
    try:
        last=None
        for _ in range(180):
            probe=f'''import json,subprocess,time
from pathlib import Path
r=Path({ROOT!r});jobs=dict(x.split() for x in (r/'jobs.tsv').read_text().splitlines());ids=','.join(jobs.values())
queue=subprocess.check_output(['squeue','-h','-j',ids,'-o','%i|%T|%M|%R'],text=True)
account=subprocess.check_output(['sacct','-n','-P','-j',ids,'--format=JobID,State,ExitCode,Elapsed,NodeList'],text=True)
logs={{p.name:p.read_text(errors='replace')[-2400:] for p in (r/'logs').glob('*') if p.stat().st_size and not p.name.startswith('environment')}}
progress=[{{'path':str(p.relative_to(r)),**json.loads(p.read_text())}} for p in (r/'pythia/results').glob('*/*/*/progress.json')]
result={{'time':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'queue':queue,'account':account,'logs':logs,'pythia_gate':json.loads((r/'pythia/validation.json').read_text()) if (r/'pythia/validation.json').exists() else None,'quality_progress':progress}}
print(json.dumps(result))
'''
            _,out,err=c.exec_command('ssh -o BatchMode=yes manage2 '+shlex.quote('python3 -c '+shlex.quote(probe)))
            raw=out.read().decode();e=err.read().decode();assert out.channel.recv_exit_status()==0,e
            result=json.loads(raw);(LOCAL/'latest-live-check.json').write_text(json.dumps(result,indent=2))
            summary=json.dumps({'time':result['time'],'queue':result['queue'],'logs':result['logs'],'pythia_gate':result['pythia_gate'],'quality_progress':result['quality_progress']})
            if summary!=last:print(summary,flush=True);last=summary
            if any('|'+s in result['account'] for s in ['FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL']):raise RuntimeError('Campaign execution failed; inspect latest-live-check.json and preserve attempt')
            if result['pythia_gate'] and result['quality_progress']:
                print('VERIFIED_MODEL_GATE_AND_ADVANCING_QUALITY',flush=True);return
            time.sleep(20)
        raise TimeoutError('Foreground check window exhausted; inspect actual state')
    finally:c.close()
if __name__=='__main__':main()
