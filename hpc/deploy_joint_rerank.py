"""New frozen design release: joint attention normalization, fresh diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import tarfile
from bibalex_remote import connect,execute
from query_rerank_probe import build_probe,content_hash

REPO=Path(__file__).resolve().parents[1]
NAME='swa-joint-rerank-diagnostic-20261106-r1'
LOCAL=REPO/'artifacts'/NAME
REMOTE='/cluster/users/alex116u1/data/'+NAME
ENV='/cluster/users/alex116u1/data/phase3-k80-20260909/environment'
CANONICAL=REPO/'artifacts/swa-diffusion-warmstart-20261104-r1/evidence/bibalex'
BACKGROUNDS=[
    (1511,631,'The school office filed timetables and receipts. A caretaker inspected the stairs and repaired the windows.\n'),
    (1709,853,'The market clerk counted baskets and parcels. A ledger recorded the stall numbers and delivery dates.\n'),
    (1901,467,'The railway archive holds maps and maintenance reports. Engineers checked the platform signs and bridge supports.\n'),
    (2203,971,'The research library stores manuscripts and notebooks. Staff checked the cabinets and cataloged recent donations.\n')]


def freeze():
    LOCAL.mkdir(parents=True,exist_ok=True)
    if (LOCAL/'jobs.tsv').exists():raise RuntimeError('release already submitted')
    previous=REPO/'artifacts/swa-query-rerank-diagnostic-20261106-r2'
    tokenizer_path=REPO/'artifacts/swa-weak-diffusion-20261105-r1/tokenizer.json'
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(tokenizer_path))
    probe=build_probe(lambda s:tokenizer.encode(s,add_special_tokens=False).ids,backgrounds=BACKGROUNDS)
    plan=json.loads((previous/'plan.json').read_text());plan['remote_root']=REMOTE
    cases=[]
    for method,capacity,routing,norm in [('frozen_swa',128,False,None),('frozen_wide_swa',251,False,None),
        ('legacy_query_rerank',128,True,'anchored'),('query_rerank',128,True,'joint'),('oracle_source',128,True,'joint')]:
        cases.append(dict(id=method,method=method,capacity=capacity,hops=1,alpha=.1,seed=1729,
            sink='frozen',sink_position_capacity=128,mode='anchored_ppr',routing=routing,normalization=norm))
    plan.update(cases=cases,joint_normalization=True,probe_background_seeds=[x[0] for x in BACKGROUNDS],
        probe_content_sha256=content_hash(probe),
        supersedes_design='swa-query-rerank-diagnostic-20261106-r2; prior formula was correctly implemented but capped the remote branch at10%. This new design is not a reinterpretation of old outcomes.',
        rerank=dict(normalization='one joint softmax over local, unique remote candidates and frozen KV',eta=None,
            legacy_control_eta=.1,bridges=8,parents=4,max_candidates=32,layers=list(range(24)),
            source='each frozen KV slot enters the normalization once; physical/sink mass may change with candidates',
            fallback='local plus frozen KV if remote candidates absent',
            equivalence_gate='full remote candidate support must match ordinary physical247 wide SWA outputs, CE and tiny-reference gradients',
            oracle='source record span inserted ONLY at final query, ONLY within two-hop support; no answer labels'),
        scope='New user-authorized joint-normalization design, forward-only pretrained Qwen, four fresh backgrounds; no optimizer or held-out test evaluation.')
    for n,obj in [('probe.json',probe),('plan.json',plan)]:
        (LOCAL/n).write_text(json.dumps(obj,indent=2)+'\n')
    (LOCAL/'canonical-prefix.pt').write_bytes((CANONICAL/'frozen-prefix.pt').read_bytes())
    names=[n for n in json.loads((previous/'source-sha256.json').read_text()) if n!='hpc/deploy_query_rerank.py']
    names+=['hpc/deploy_joint_rerank.py']
    hashes={n:hashlib.sha256((REPO/n).read_bytes()).hexdigest() for n in names}
    (LOCAL/'source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    with tarfile.open(LOCAL/'release.tar.gz','w:gz') as tar:
        for n in names:tar.add(REPO/n,arcname=n)
    for n in ['gate.sh','run.sh']:
        text=(previous/n).read_text().replace(str(previous.name),NAME).replace('query_rerank_gate','joint_rerank_gate').replace('query_rerank_diagnostic','joint_rerank_diagnostic')
        (LOCAL/n).write_bytes(text.encode())
    return plan


def main():
    p=argparse.ArgumentParser();p.add_argument('--submit',action='store_true');a=p.parse_args()
    freeze();print('FROZEN_JOINT_DIAGNOSTIC',LOCAL,flush=True)
    if not a.submit:return
    client=connect()
    try:
        if execute(client,f'test ! -e {REMOTE} && mkdir -p {REMOTE}/release {REMOTE}/logs {REMOTE}/results'):
            raise RuntimeError('remote root exists or unavailable')
        with client.open_sftp() as s:
            for n in ['release.tar.gz','source-sha256.json','plan.json','probe.json','canonical-prefix.pt','gate.sh','run.sh']:
                s.put(str(LOCAL/n),REMOTE+'/'+n)
        script=f'''set -euo pipefail
cd {REMOTE}
tar -xzf release.tar.gz -C release
bash -n gate.sh run.sh release/hpc/hpc_runtime.sh
gate=$(sbatch --parsable --output=logs/gate-%j.out --error=logs/gate-%j.err gate.sh)
printf 'gate\\t%s\\n' "$gate" > jobs.tsv
run=$(sbatch --parsable --array=0-4%2 --dependency="afterok:$gate" --kill-on-invalid-dep=yes --output=logs/run-%A_%a.out --error=logs/run-%A_%a.err run.sh)
printf 'diagnostics\\t%s\\n' "$run" >> jobs.tsv
cat jobs.tsv
'''
        if execute(client,'bash -c '+shlex.quote(script)):raise RuntimeError('submission failed; inspect jobs.tsv')
        with client.open_sftp() as s:s.get(REMOTE+'/jobs.tsv',str(LOCAL/'jobs.tsv'))
    finally:client.close()

if __name__=='__main__':main()
