"""Collect only compact follow-up evidence, preserving the remote model files."""
import json
import stat

from deploy_temporal_ppr import mohesr_connect,execute
from deploy_ungated_selector_control import LOCAL,REMOTE,SOURCE


def main():
    job=(LOCAL/'jobs.tsv').read_text().split()[1]
    c=mohesr_connect()
    try:
        execute(c,f'sacct -j {job} --format=JobID,State,ExitCode,Elapsed -n',True)
        with c.open_sftp() as s:
            def fetch(remote,local):
                try:
                    with s.open(remote,'rb') as handle:raw=handle.read()
                except FileNotFoundError:return None
                local.parent.mkdir(parents=True,exist_ok=True)
                temp=local.with_suffix(local.suffix+'.download');temp.write_bytes(raw);temp.replace(local)
                return raw
            for name in [f'logs/run-{job}.out',f'logs/run-{job}.err','REPORT.json','REPORT.md','INCOMPLETE.json']:
                raw=fetch(REMOTE+'/'+name,LOCAL/name)
                if raw is not None and name.endswith(('.out','.err')):
                    print(name+'\n'+'\n'.join(raw.decode().splitlines()[-24:]),flush=True)
            def walk(remote,local):
                for entry in s.listdir_attr(remote):
                    if stat.S_ISDIR(entry.st_mode):walk(remote+'/'+entry.filename,local/entry.filename)
                    elif entry.filename.endswith(('.json','.jsonl')):
                        fetch(remote+'/'+entry.filename,local/entry.filename)
            walk(REMOTE+'/results',LOCAL/'results')
            walk(REMOTE+'/additional-results',LOCAL/'additional-results')
            # Small original PPR training traces support independent replay checks.
            plan=json.loads((LOCAL/'plan.json').read_text())
            for case in plan['cases']:
                if case['method']=='ppr_semantic_k8_ungated':
                    name='results/'+case['id']+'/attempt-1/metrics.jsonl'
                    fetch(SOURCE+'/'+name,LOCAL/'original-evidence'/name)
            train=[];evaluations=[]
            for path in (LOCAL/'results').glob('*/attempt-1/complete.json'):
                row=json.loads(path.read_text());train.append(row['identity']['case']['id'])
            for path in (LOCAL/'additional-results').glob('*/complete.json'):
                row=json.loads(path.read_text());evaluations.append(row['case']['id'])
            failures=[]
            for pattern in ['**/FAILED.json','**/REPRODUCTION-FAILED.json']:
                for path in LOCAL.glob(pattern):failures.append(json.loads(path.read_text()))
            result=dict(training_complete=len(train),additional_evaluations_complete=len(evaluations),failures=failures)
            (LOCAL/'latest-status.json').write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps(result,indent=2),flush=True)
    finally:c.close()


if __name__=='__main__':main()
