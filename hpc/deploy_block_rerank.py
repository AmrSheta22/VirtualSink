"""Freeze shared-block routing with a matched attention-dot-product SWA control."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import tarfile
from bibalex_remote import connect,execute
from query_rerank_probe import build_probe,content_hash

REPO=Path(__file__).resolve().parents[1]
NAME='swa-block-rerank-diagnostic-20261106-r1'
LOCAL=REPO/'artifacts'/NAME
REMOTE='/cluster/users/alex116u1/data/'+NAME
CANONICAL=REPO/'artifacts/swa-diffusion-warmstart-20261104-r1/evidence/bibalex'
BACKGROUND=[
    (2503,643,'The village office listed footpaths and drainage repairs. Volunteers checked the notice boards and meeting rooms.\n'),
    (2707,877,'The college archive contains lecture notes and examination records. A clerk inspected the shelves and numbered the folders.\n'),
    (2909,499,'The workshop ledger tracks equipment and replacement parts. Engineers checked the benches and repaired several cabinets.\n'),
    (3109,983,'The park office recorded trail maintenance and visitor counts. Rangers checked the gates and measured the wooden fences.\n')]


def freeze():
    LOCAL.mkdir(parents=True,exist_ok=True)
    if (LOCAL/'jobs.tsv').exists():raise RuntimeError('release already submitted')
    previous=REPO/'artifacts/swa-joint-rerank-diagnostic-20261106-r1'
    tokenizer_path=REPO/'artifacts/swa-weak-diffusion-20261105-r1/tokenizer.json'
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(tokenizer_path))
    probe=build_probe(lambda s:tokenizer.encode(s,add_special_tokens=False).ids,backgrounds=BACKGROUND)
    plan=json.loads((previous/'plan.json').read_text())
    cases=[]
    for method,capacity,routing,candidate_mode,budget in [
        ('frozen_swa',128,False,None,124),('budget_swa',128,True,'adjacent',156),
        ('frozen_wide_swa',251,False,None,247),('prior_query_rerank',128,True,'paths',156),
        ('query_rerank',128,True,'block',156),('oracle_source',128,True,'block',156)]:
        cases.append(dict(id=method,method=method,capacity=capacity,hops=1,alpha=.1,seed=1729,
            sink='frozen',sink_position_capacity=128,mode='anchored_ppr',routing=routing,
            normalization='joint' if routing else None,candidate_mode=candidate_mode,physical_read_budget=budget))
    plan.update(cases=cases,remote_root=REMOTE,block_routing=True,training_reference='budget_swa',
        probe_background_seeds=[x[0] for x in BACKGROUND],probe_content_sha256=content_hash(probe),
        supersedes_design='New user continue after verified joint diagnostic. Old gates/outcomes unchanged. Shared contiguous block and attention-matmul budget control.',
        rerank=dict(normalization='joint',bridges=8,parents=4,block_width=32,
            block_selection='mean-head two-hop probability mass through8localbridges, all parent probabilities in each older32tokenblock; maxblock, oldest on ties',
            sharing='same32 original positions in ALL heads; each head uses its own currentQ and GQA K/V',
            budget_control='nearest32older positions in identical split backend = ordinary physical156 SWA. Same issued QK/AV dimensions and causal valid-edge counts as block routing. Selection overhead is additional and measured, not called FLOP matched.',
            oracle='source-span positions only at final query within two-hop support, no answer labels'),
        future_training='Only if fixed NEW budget-reference gate passes: NEW release budget_swa156/wide247/prior_path_joint/shared_block_joint x3seeds1729/2718/3141,512updates each,matching1024block orders andattentiononlyFP32AdamW2e-5warmup32cosine512wd.01clip1;validation0..15at0/32/64/128/256/384/512;freshfinaltest144..207 fixed512only plusnewconfirmationbackgrounds. No further arms or tuning.',
        scope='Six pretrained forward-only methods, four fresh backgrounds each. Primary control matched for attention dot-product work, not total FLOPs/selection time/KV storage. No optimizer or held-out LM test.')
    plan['decision_rule']['interpretation']='Same threshold magnitudes, now versus budget_swa156; all conditions must pass before training. No outcome-driven threshold or block-selection changes.'
    for n,obj in [('probe.json',probe),('plan.json',plan)]:
        (LOCAL/n).write_text(json.dumps(obj,indent=2)+'\n')
    (LOCAL/'canonical-prefix.pt').write_bytes((CANONICAL/'frozen-prefix.pt').read_bytes())
    names=[n for n in json.loads((previous/'source-sha256.json').read_text()) if n!='hpc/deploy_joint_rerank.py']
    names+=['hpc/deploy_block_rerank.py','hpc/run_block_rerank.py','tests/test_block_rerank.py']
    hashes={n:hashlib.sha256((REPO/n).read_bytes()).hexdigest() for n in names}
    (LOCAL/'source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    with tarfile.open(LOCAL/'release.tar.gz','w:gz') as tar:
        for n in names:tar.add(REPO/n,arcname=n)
    for n in ['gate.sh','run.sh']:
        text=(previous/n).read_text().replace(previous.name,NAME).replace('joint_rerank_gate','block_rerank_gate').replace('joint_rerank_diagnostic','block_rerank_diagnostic')
        text=text.replace('hpc/run_query_rerank.py','hpc/run_block_rerank.py')
        if n=='gate.sh':text=text.replace('tests/test_query_rerank.py','tests/test_block_rerank.py tests/test_query_rerank.py')
        (LOCAL/n).write_bytes(text.encode())


def main():
    p=argparse.ArgumentParser();p.add_argument('--submit',action='store_true');a=p.parse_args()
    freeze();print('FROZEN_BLOCK_DIAGNOSTIC',LOCAL,flush=True)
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
run=$(sbatch --parsable --array=0-5%2 --dependency="afterok:$gate" --kill-on-invalid-dep=yes --output=logs/run-%A_%a.out --error=logs/run-%A_%a.err run.sh)
printf 'diagnostics\\t%s\\n' "$run" >> jobs.tsv
cat jobs.tsv
'''
        if execute(client,'bash -c '+shlex.quote(script)):raise RuntimeError('submission failed; inspect jobs.tsv')
        with client.open_sftp() as s:s.get(REMOTE+'/jobs.tsv',str(LOCAL/'jobs.tsv'))
    finally:client.close()

if __name__=='__main__':main()
