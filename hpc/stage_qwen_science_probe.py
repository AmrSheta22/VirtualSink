import hashlib,json,shlex
from pathlib import Path
from mohesr_via_bibalex import connect,command

REPO=Path(__file__).resolve().parents[1]
PARENT='/nfs/slurm/alex005/VirtualSink/experiments/kv-transfer-20261109-mohesr-v1'
ROOT='/nfs/slurm/alex005/VirtualSink/experiments/qwen-science-prefix-20261118-v1'


def main():
    local=REPO/'artifacts'/ROOT.rsplit('/',1)[1];local.mkdir(exist_ok=True)
    template=json.loads((REPO/'artifacts/qwen-cross-book-prefix-20261116-v1/plan.json').read_text());prov=json.loads((REPO/'artifacts/science-prefix-and-weighted-init-20261118/book-provenance.json').read_text())
    old=(REPO/'hpc/qwen_cross_book_prefix.py').read_bytes().replace(b'\r\n',b'\n');new=(REPO/'hpc/qwen_science_prefix_probe.py').read_bytes().replace(b'\r\n',b'\n')
    plan={**template,'runner_sha256':hashlib.sha256(old).hexdigest(),'science_runner_sha256':hashlib.sha256(new).hexdigest(),'predictions':8192,'book_provenance':prov,'cases':[{'target':0,'policy':policy,**({'donor':int(policy[-1])} if policy.startswith('donor') else {})} for policy in ['own','donor0','fifo','donor1','donor2']],
          'primary':'Donor average vs own natural and FIFO afterloss1024 on the same8192targets; all/startup/tail also reported. One science book, no generality claim.','selection':'Darwin Origin of Species first prose passage, selected by title/textual boundary before outcomes; three previously fixed donors, no loss selection.'}
    for k in ['targets','target_prefix_ids','same_token_other_book']:plan.pop(k,None)
    (local/'plan-template.json').write_text(json.dumps(plan,indent=2))
    with connect() as c:
        command(c,'python3 -c '+shlex.quote(f"from pathlib import Path;r=Path({ROOT!r});assert not r.exists();r.mkdir();(r/'logs').mkdir();(r/'data').mkdir()"))
        with c.open_sftp() as s:
            s.put(str(local/'plan-template.json'),ROOT+'/plan-template.json');s.put(str(REPO/'artifacts/science-prefix-and-weighted-init-20261118/origin-of-species-body.txt'),ROOT+'/data/science-book.txt')
            for name in ['qwen_cross_book_prefix.py','qwen_science_prefix_probe.py']:
                with s.open(ROOT+'/'+name,'wb') as f:f.write((REPO/'hpc'/name).read_bytes().replace(b'\r\n',b'\n'))
        prepare=f'''import json,hashlib,numpy as np
from pathlib import Path
from tokenizers import Tokenizer
r=Path({ROOT!r});p=json.loads((r/'plan-template.json').read_text());text=(r/'data/science-book.txt').read_bytes();assert hashlib.sha256(text).hexdigest()==p['book_provenance']['body_sha256']
tok=Tokenizer.from_file(str(Path(p['model']['path'])/'tokenizer.json'));ids=np.asarray(tok.encode(text.decode()).ids,dtype='<i8');assert len(ids)>8192
np.save(r/'data/science-book.npy',ids[:8193]);path=r/'data/science-book.npy';h=hashlib.sha256(path.read_bytes()).hexdigest()
doc={{'key':'origin-species','domain':'science-book','source':'PG19train/1228.txt,Introductionprose','text_sha256':p['book_provenance']['body_sha256'],'tokens':{{'qwen':{{'path':str(path),'sha256':h,'tokens':8193}}}}}}
p['targets']=[doc];p['target_prefix_ids']=[ids[:4].astype(int).tolist()];assert all(v!=p['target_prefix_ids'][0] for v in p['donor_prefix_ids']);(r/'plan.json').write_text(json.dumps(p,indent=2));print(json.dumps({{'tokens':len(ids),'prefix':p['target_prefix_ids'],'plan_sha256':hashlib.sha256((r/'plan.json').read_bytes()).hexdigest()}}))
'''
        print(command(c,PARENT+'/environment-v2/bin/python -c '+shlex.quote(prepare)))
        script=f'''#!/bin/bash
#SBATCH --job-name=qwen-science-prefix
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --no-requeue
set -euo pipefail
echo "$(date -Is) STARTED job=$SLURM_JOB_ID host=$(hostname)"
source {PARENT}/environment-v2/bin/activate
export PYTHONPATH={ROOT}:{PARENT}:{PARENT}/release/hpc:{PARENT}/release/src:{PARENT}/upstream
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 CUBLAS_WORKSPACE_CONFIG=:4096:8
echo "$(date -Is) ENV_READY"
python -u {ROOT}/qwen_science_prefix_probe.py all --root {ROOT}
echo "$(date -Is) COMPLETED"
'''
        (local/'run.sh').write_bytes(script.encode())
        with c.open_sftp() as s:s.put(str(local/'run.sh'),ROOT+'/run.sh')
        job=command(c,f'sbatch --parsable --output={ROOT}/logs/run-%j.out --error={ROOT}/logs/run-%j.err {ROOT}/run.sh').strip();assert job.isdigit();(local/'jobs.tsv').write_text('probe\t'+job+'\n')
        with c.open_sftp() as s:s.put(str(local/'jobs.tsv'),ROOT+'/jobs.tsv');s.get(ROOT+'/plan.json',str(local/'plan.json'))
        print('SCIENCE_JOB',job,flush=True)


if __name__=='__main__':main()
