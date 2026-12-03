"""Version a cache-aligned export preflight; scientific training is unchanged."""
import json,shlex,hashlib
from pathlib import Path
from bibalex_remote import connect
from deploy_weighted_mixture_optimization import ROOT as OLD,ENV,REPO

ROOT=OLD.replace('-v1','-v2')


def main():
    c=connect();local=REPO/'artifacts'/ROOT.rsplit('/',1)[1];local.mkdir(parents=True,exist_ok=True);jobs={}
    def execute(cmd):
        _,o,e=c.exec_command(cmd);raw=o.read().decode();error=e.read().decode();assert o.channel.recv_exit_status()==0,error or raw;return raw.strip()
    def python(code):return execute(ENV+'/bin/python -c '+shlex.quote(code))
    def upload(path,data):
        with c.open_sftp() as s:
            with s.open(ROOT+'/'+path,'wb') as f:f.write(data)
    try:
        print(python(f'''import json,shutil,hashlib
from pathlib import Path
p=Path({OLD!r});r=Path({ROOT!r});assert not r.exists();assert not list((p/'training').glob('*/metrics.jsonl'))
r.mkdir();shutil.copytree(p/'release',r/'release',ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc','*.pyo'))
shutil.copytree(p/'allocation',r/'allocation',ignore=shutil.ignore_patterns('__pycache__','budgets','observations'))
for n in ['logs','training','results']:(r/n).mkdir()
for n in ['initial.pt','PROTOCOL.md']:shutil.copyfile(p/n,r/n)
d=json.loads((p/'design.json').read_text());d['gate_repair_parent']=str(p);d['gate_repair']='Export-only preflight independently warms reloaded RoPE cache to same training position before comparison; tolerance unchanged. No changes to training/serving code.'
(r/'design.json').write_text(json.dumps(d,indent=2))
'''),flush=True)
        upload('release/hpc/run_weighted_mixture_optimization.py',(REPO/'hpc/run_weighted_mixture_optimization.py').read_bytes().replace(b'\r\n',b'\n'))
        print(python(f'''import ast,json,sys,hashlib
from pathlib import Path
p=Path({OLD!r});r=Path({ROOT!r});sys.path.insert(0,str(r/'release/hpc'));from freeze_source_manifest import collect_sources
old=json.loads((p/'source-sha256.json').read_text());new=collect_sources(r/'release');changed=[n for n,h in old.items() if new[n]!=h];assert changed==['hpc/run_weighted_mixture_optimization.py'],changed
def functions(path):return {{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}}
a=functions(p/'release'/changed[0]);b=functions(r/'release'/changed[0]);assert a.keys()==b.keys();assert [n for n in a if a[n]!=b[n]]==['gate']
(r/'source-sha256.json').write_text(json.dumps(new,indent=2));m=json.loads((p/'prepared.json').read_text());m['source_sha256']=hashlib.sha256((r/'source-sha256.json').read_bytes()).hexdigest();m['design_sha256']=hashlib.sha256((r/'design.json').read_bytes()).hexdigest();(r/'prepared.json').write_text(json.dumps(m,indent=2))
(r/'gate-recovery-provenance.json').write_text(json.dumps({{'parent':str(p),'changed_scientific_functions':['gate'],'training_and_evaluation_functions_AST_identical':True,'initializer_and_document_tokens_unchanged':True,'previous_gate_gpu_seconds':214,'no_training_preceded_gate_repair':True,'same_export_tolerance':True}},indent=2))
print('FROZEN_GATE_ONLY_REPAIR',m['source_sha256'])
'''),flush=True)
        # New operational paths, retaining the frozen scientific modules.
        with c.open_sftp() as s:
            for name in ['single-worker.py']+['single-'+n+'.sh' for n in ['train','review','dev','select','test','report']]:
                with s.open(OLD+'/allocation/'+name) as f:body=f.read().decode().replace(OLD,ROOT)
                upload('allocation/'+name,body.encode());(local/name).write_text(body)
            with s.open(OLD+'/gate.sh') as f:gate=f.read().decode().replace(OLD,ROOT)
        gate=gate.replace('#SBATCH --cpus-per-task=4','#SBATCH --cpus-per-task=1').replace('#SBATCH --mem=40G','#SBATCH --mem=7G')
        gate=gate.replace(ENV+'/bin/python -u hpc/run_weighted_mixture_optimization.py gate',ENV+'/bin/python -m pytest -q tests/test_weighted_mixture_optimization.py tests/test_kv_scale_recovery.py\n'+ENV+'/bin/python -u hpc/run_weighted_mixture_optimization.py gate')
        upload('gate.sh',gate.encode());(local/'gate.sh').write_text(gate)
        print(python(f'''import json,hashlib
from pathlib import Path
r=Path({ROOT!r});a=r/'allocation';p=a/'single-allocation-manifest.json';m=json.loads(p.read_text());m['script_sha256']={{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in a.glob('single-*.sh')}};m['worker_sha256']=hashlib.sha256((a/'single-worker.py').read_bytes()).hexdigest();m['gate_repair']='See gate-recovery-provenance.json';p.write_text(json.dumps(m,indent=2));print('OPERATIONAL_MANIFEST_REFRESHED')
'''),flush=True)
        def submit(name,dep=None,array=None):
            cmd=f'sbatch --parsable --kill-on-invalid-dep=yes --output={ROOT}/logs/{name}-%A_%a.out --error={ROOT}/logs/{name}-%A_%a.err '
            if dep:cmd+='--dependency='+('afterany:' if name=='review' else 'afterok:')+jobs[dep]+' '
            if array:cmd+='--array='+array+' '
            jobs[name]=execute(cmd+ROOT+('/gate.sh' if name=='gate' else '/allocation/single-'+name+'.sh'))
            raw=json.dumps(jobs,indent=2);upload('jobs.json',raw.encode());(local/'jobs.json').write_text(raw)
            print('SUBMITTED',name,jobs[name],'ETA full study60-75h after training admission plus queueing; gate <=1h, measured throughput pending.',flush=True)
        submit('gate');submit('train','gate','0-19%5');submit('review','train');submit('dev','review','0-11%5');submit('select','dev');submit('test','select','0-17%5');submit('report','test')
        (REPO/'artifacts/latest-weighted-mixture-root.txt').write_text(ROOT)
        with c.open_sftp() as s:
            for n in ['source-sha256.json','design.json','prepared.json','gate-recovery-provenance.json']:s.get(ROOT+'/'+n,str(local/n))
    finally:c.close()


if __name__=='__main__':main()
