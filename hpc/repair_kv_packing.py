"""Recover only the two launcher failures; retain healthy single-GPU workers."""
import hashlib,json,shlex
from pathlib import Path
from bibalex_remote import connect,execute
from pack_kv_diversity import ROOT,ENV,REPO
PARENT=ROOT+'/allocation-v2'
V=ROOT+'/allocation-v3'
LOCAL=REPO/'artifacts/pythia-kv-diversity-volume-20261109-v1/allocation-v3'

def main():
    LOCAL.mkdir(parents=True,exist_ok=True);c=connect()
    try:
        before=f'''import json,subprocess,shutil,hashlib
from pathlib import Path
r=Path({ROOT!r});p=Path({PARENT!r});v=Path({V!r});assert not v.exists();jobs=dict(x.split() for x in (r/'jobs.tsv').read_text().splitlines())
v.mkdir();(v/'observations').mkdir();(v/'jobs-before-repair.tsv').write_bytes((r/'jobs.tsv').read_bytes());(v/'steps-before.txt').write_text(subprocess.check_output(['scontrol','show','step',jobs['train4']],text=True));(v/'startup-stall.txt').write_text((r/'logs/packing-train23-273467_4294967294.out').read_text())
for i in [4,5,2,3]:
 case=json.loads((r/'design.json').read_text())['cases'][i];q=r/'training'/case['label']
 if q.exists():
  evidence=v/('prior-case'+str(i));evidence.mkdir()
  for name in ['metrics.jsonl','updates.jsonl','identity.json','initial.json']:
   if (q/name).exists():shutil.copyfile(q/name,evidence/name)
for group in [['report','review','test','dev'],['train4','train2']]:subprocess.run(['scancel','--state=PENDING' if group[0]=='report' else '--full']+list(dict.fromkeys(jobs[k] for k in group)),check=True)
# All model checkpoints/data/source remain untouched. Only failed launchers stop.
(v/'control-evidence.txt').write_text(subprocess.check_output(['sacct','-n','-P','-j',','.join(sorted(set(jobs.values()))),'--format=JobID,State,ElapsedRaw,NodeList'],text=True))
print(json.dumps(jobs))
'''
        assert execute(c,ENV+'/bin/python -c '+shlex.quote(before))==0
        with c.open_sftp() as s:
            with s.open(V+'/jobs-before-repair.tsv') as f:old=dict(x.split() for x in f.read().decode().splitlines())
            scripts={}
            for name in ['train45','train23','dev','review','test','report']:
                with s.open(PARENT+'/'+name+'.sh') as f:text=f.read().decode()
                text=text.replace(PARENT,V).replace('--gres=gpu:1 --gpu-bind','--gres=gpu:1 --mem=24G --gpu-bind')
                text=text.replace('comp001,comp004','comp001,comp007,comp004')
                if name in ['train45','train23']:
                    # Conservatively reserve ten minutes for the prior failed
                    # two-GPU allocation, keeping original6h/24h total caps.
                    text=text.replace('#SBATCH --time=24:00:00','#SBATCH --time=23:50:00').replace('#SBATCH --time=06:00:00','#SBATCH --time=05:50:00')
                    text=text.replace('set -euo pipefail',f'#SBATCH --nodelist={"comp006" if name=="train45" else "comp010"}\nset -euo pipefail',1)
                scripts[name]=text
            hashes={};raw=(REPO/'hpc/kv_packed_launch.py').read_bytes().replace(b'\r\n',b'\n')
            with s.open(V+'/kv_packed_launch.py','wb') as f:f.write(raw)
            hashes['kv_packed_launch.py']=hashlib.sha256(raw).hexdigest()
            for name,text in scripts.items():
                raw=text.encode();(LOCAL/(name+'.sh')).write_bytes(raw)
                with s.open(V+'/'+name+'.sh','wb') as f:f.write(raw)
                hashes[name+'.sh']=hashlib.sha256(raw).hexdigest()
            with s.open(V+'/launcher-sha256.json','w') as f:f.write(json.dumps(hashes,indent=2))
        jobs={k:old[k] for k in ['prepare','gate','train0','train7','train1','train6']};journal={}
        def submit(name,dep=None,array=None):
            cmd=f'sbatch --parsable --kill-on-invalid-dep=yes --output={ROOT}/logs/packing-v3-{name}-%A_%a.out --error={ROOT}/logs/packing-v3-{name}-%A_%a.err '
            if dep:cmd+='--dependency='+dep+' '
            if array:cmd+='--array='+array+' '
            _,o,e=c.exec_command(cmd+V+'/'+name+'.sh');out=o.read().decode().strip();err=e.read().decode();assert o.channel.recv_exit_status()==0,err;journal[name]=out
            with c.open_sftp() as s:
                with s.open(V+'/submission-journal.json','w') as f:f.write(json.dumps(journal,indent=2))
            print(name,out,flush=True);return out
        a=submit('train45');jobs['train4']=jobs['train5']=a;b=submit('train23');jobs['train2']=jobs['train3']=b
        dep='afterany:'+':'.join(sorted(set(jobs['train'+str(i)] for i in [1,2,3,4,5,6,7])));jobs['dev']=submit('dev',dep,'0-5');jobs['review']=submit('review','afterok:'+jobs['dev']);jobs['test']=submit('test','afterok:'+jobs['review'],'0-17');jobs['report']=submit('report','afterany:'+jobs['test'])
        plan={'parent':PARENT,'repair':'explicit24Gmemory peroneGPU srun step; priorstep reserved48G andblockedpeer; move startup-stalledcomp007 pairtohealthycomp010','healthy_running_jobs_preserved':[old['train7'],old['train1'],old['train6']],'science_data_model_objective_endpoints_unchanged':True,'rollback_policy':'Same seed/order and checkpoint; canonical metrics/update log reconciliation archives any replayed rows. No checkpoint reselection.','old_failed_gpu_allocation_budget_deducted_seconds_per_node':600,'jobs':jobs}
        (LOCAL/'plan.json').write_text(json.dumps(plan,indent=2));(LOCAL/'jobs.tsv').write_text(''.join(k+'\t'+v+'\n' for k,v in jobs.items()))
        with c.open_sftp() as s:
            s.put(str(LOCAL/'plan.json'),V+'/plan.json');s.put(str(LOCAL/'jobs.tsv'),V+'/jobs.tsv');s.put(str(LOCAL/'jobs.tsv'),ROOT+'/jobs.tsv')
            for name in ['steps-before.txt','startup-stall.txt','control-evidence.txt','jobs-before-repair.tsv','launcher-sha256.json']:s.get(V+'/'+name,str(LOCAL/name))
        print(json.dumps(plan,indent=2))
    finally:c.close()
if __name__=='__main__':main()
