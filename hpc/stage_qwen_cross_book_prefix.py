"""One bounded GPU allocation for a frozen cross-book prefix-swap probe."""
import hashlib,io,json,shlex,tarfile
from pathlib import Path
import numpy as np
from qwen_cross_book_prefix import donor_indices
from mohesr_via_bibalex import connect,command

REPO=Path(__file__).resolve().parents[1]
PARENT='/nfs/slurm/alex005/VirtualSink/experiments/kv-transfer-20261109-mohesr-v1'
ROOT='/nfs/slurm/alex005/VirtualSink/experiments/qwen-cross-book-prefix-20261116-v1'


def main():
    local=REPO/'artifacts'/ROOT.rsplit('/',1)[1];local.mkdir(exist_ok=True)
    evidence=REPO/'artifacts/kv-transfer-20261109-mohesr-confirmation-r2/final-evidence.tar.gz'
    with tarfile.open(evidence) as t:
        m=json.load(t.extractfile('data-manifest.json'));prefixes=[np.load(io.BytesIO(t.extractfile('tokens/'+b['key']+'.npy').read()))[:4].astype(int).tolist() for b in m['pg19']]
        source=t.extractfile('source-sha256.json').read();manifest=t.extractfile('data-manifest.json').read()
    donors=donor_indices(prefixes);same=next(i for i in range(4,len(prefixes)) if prefixes[i]==prefixes[0])
    runner=(REPO/'hpc/qwen_cross_book_prefix.py').read_bytes().replace(b'\r\n',b'\n')
    plan={'parent':PARENT,'model':m['models']['qwen'],'scientific_source_sha256':hashlib.sha256(source).hexdigest(),'data_manifest_sha256':hashlib.sha256(manifest).hexdigest(),'runner_sha256':hashlib.sha256(runner).hexdigest(),
          'targets':m['pg19'][:4],'target_prefix_ids':prefixes[:4],'donors':[m['pg19'][i] for i in donors],'donor_prefix_ids':[prefixes[i] for i in donors],'same_token_other_book':m['pg19'][same],
          'predictions':3072,'cache_saved':1024,'cache_transient':1025,'no_training':True,'cases':[],
          'primary':'Equal-weight all12donor-target pairs post-index1024 CE vs same-target retained own-prefix natural baseline; no best-donor selection.',
          'secondary':'All/startup/transition/tail regions; each donor/target; compare foreign-prefix vs FIFO with same1024total saved slots.',
          'selection':'First4pinnedPG19test documents; first3later distinct token-prefix sequences excluding every target prefix, no loss-based choice. Targets already studied, exploratory.',
          'alignment':'First4input tokens/next-token losses unchanged; after priming replace protectedKV with captured donorKV, score input4 onward. Same-content control tests parity with original full natural trajectory.',
          'gates':'Same-content maxCE<.003 vs natural; each donor1153independentDelta cached full-logit predictions atol.003/rtol.0001 and finite; immutable prefix.',
          'budget':'OneGPU4hour hard allocation maximum, no training, no recurring scheduler. Stop/preserve numeric-gate failure; execution failure requires new release.',
          'limitations':'Four targets share identical first4token IDs; three donor prefixes; one frozen model. No generalization/significance or learned-prefix training claim.'}
    for i in range(4):
        for policy in ['own','donor0','fifo','donor1','donor2']:
            case={'target':i,'policy':policy}
            if policy.startswith('donor'):case['donor']=int(policy[-1])
            plan['cases'].append(case)
    (local/'plan.json').write_text(json.dumps(plan,indent=2))
    script=f'''#!/bin/bash
#SBATCH --job-name=qwen-cross-book-prefix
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
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 CUBLAS_WORKSPACE_CONFIG=:4096:8
echo "$(date -Is) ENV_READY job=$SLURM_JOB_ID"
python -m pytest -q {ROOT}/test_cross_book_prefix.py
python -u {ROOT}/qwen_cross_book_prefix.py all --root {ROOT}
echo "$(date -Is) COMPLETED"
'''
    (local/'run.sh').write_bytes(script.encode())
    with connect() as c:
        setup=f"from pathlib import Path; r=Path({ROOT!r}); assert not r.exists(); r.mkdir(); (r/'logs').mkdir()"
        command(c,'python3 -c '+shlex.quote(setup))
        with c.open_sftp() as s:
            s.put(str(local/'plan.json'),ROOT+'/plan.json');s.put(str(local/'run.sh'),ROOT+'/run.sh')
            for src,dst in [(REPO/'hpc/qwen_cross_book_prefix.py','qwen_cross_book_prefix.py'),(REPO/'tests/test_cross_book_prefix.py','test_cross_book_prefix.py')]:
                with s.open(ROOT+'/'+dst,'wb') as f:f.write(src.read_bytes().replace(b'\r\n',b'\n'))
        job=command(c,f'sbatch --parsable --output={ROOT}/logs/run-%j.out --error={ROOT}/logs/run-%j.err {ROOT}/run.sh').strip();assert job.isdigit()
        (local/'jobs.tsv').write_text('probe\t'+job+'\n')
        with c.open_sftp() as s:s.put(str(local/'jobs.tsv'),ROOT+'/jobs.tsv')
        print(json.dumps({'job':job,'root':ROOT,'targets':[b['key'] for b in plan['targets']],'donors':[b['key'] for b in plan['donors']],'cases':20,'predictions_per_case':3072,'planned_scoring_hours_approx':20*3072*.05/3600}))


if __name__=='__main__':main()
