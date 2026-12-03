"""Independent consistency checks for the bounded resumed optimization."""
import json,math,sys
from pathlib import Path
import numpy as np
import torch
from run_prefix_kv import sha,write
from run_kv_factorial import verify_sources
from qwen_continuation_plan import cases,SIZES,SEEDS,SNAPSHOTS,PEAK,factor,replay_order
from run_qwen_continuation import meta,folder,checked,parent_losses

def audit(root):
    verify_sources(root);m=meta(root);stats=json.loads((root/'statistics.json').read_text());proofs=[json.loads(p.read_text()) for p in (root/'allocation/observations').glob('*.json')]
    for c in cases():
        p=folder(root,cases().index(c));i=cases().index(c);summary=json.loads((p/'summary.json').read_text());rows=[json.loads(line) for line in (p/'metrics.jsonl').read_text().splitlines()];ck=torch.load(p/'resume.pt',map_location='cpu');parent=torch.load(m['parents'][c['label']]['resume_path'],map_location='cpu');final=torch.load(p/'final.pt',map_location='cpu')
        assert parent['step']==4096 and ck['step']==1024 and ck['global_step']==5120
        assert summary['steps']==5120 and summary['additional_input_tokens']==4194304 and summary['unique_input_tokens']==16777216 and summary['data_replayed'] and summary['backbone_unchanged']
        assert sha(p/'final.pt')==summary['final_sha256']==sha(p/'step5120.pt')
        assert final.keys()==ck['memory'].keys() and all(torch.equal(v,ck['memory'][n]) and torch.isfinite(v).all() for n,v in final.items())
        assert all(int(v['step'])==5120 for v in ck['optimizer']['state'].values())
        assert [x['step'] for x in rows]==list(range(1,1025)) and [x['global_step'] for x in rows]==list(range(4097,5121))
        for x in rows:
            assert x['adam_step_before']==4096+x['step']-1 and x['adam_step_after']==4096+x['step']
            for k in PEAK:assert abs(x['used_lr'][k]-PEAK[k]*factor(x['step']-1))<1e-15 and abs(x['next_lr'][k]-PEAK[k]*factor(x['step']))<1e-15
        assert all(x>0 for x in rows[0]['optimizer_update_l2'].values()) and all(v>0 for v in rows[-1]['next_lr'].values())
        replay=m['replays'][str(c['seed'])];assert sha(replay['order_path'])==replay['order_sha256'] and sha(replay['stream_path'])==replay['stream_sha256']
        semantic=np.load(Path(m['parent_root'])/'data'/f'mixture-{c["seed"]}-semantic.npy');expected,wanted=replay_order(semantic,c['seed']);assert np.array_equal(np.load(replay['order_path']),expected) and np.array_equal(np.load(replay['semantic_path']),wanted)
        for step in SNAPSHOTS:
            q=json.loads((p/'qualification'/f'step{4096+step}.json').read_text());assert q['checkpoint_sha256']==sha(p/f'step{4096+step}.pt') and q['oracle']['independent_cached_oracle_passed']
            docs=range(len(m['books']['dev'])) if step==1024 else m['probe_indices']
            for j in docs:checked(root,i,step,j)
    for size in SIZES:
        pair=[c for c in cases() if c['size']==size];found=[next(x for x in proofs if x['label']=='train-'+c['label']) for c in pair]
        assert found[0]['host']==found[1]['host'] and found[0]['gpu_uuid']!=found[1]['gpu_uuid']
        indices=[i for i,c in enumerate(cases()) if c['size']==size]
        for region in ['all','post']:
            a=0 if region=='all' else 1024;deltas=[]
            for domain in ['books','general','science']:
                docs=[j for j,b in enumerate(m['books']['dev']) if b['domain']==domain];base=np.mean([[parent_losses(root,i,j)[a:].mean() for j in docs] for i in indices]);after=np.mean([[checked(root,i,1024,j)[a:].mean() for j in docs] for i in indices]);stored=stats['models'][size]['final_development'][region][domain]
                assert abs(base-stored['parent_ce'])<1e-12 and abs(after-stored['continued_ce'])<1e-12;deltas.append(after-base)
            assert abs(np.mean(deltas)-stats['models'][size]['contrasts_vs_parent'][region]['balanced']['ce_delta'])<1e-12
    write(root/'FINAL-VERIFIED.json',{'passed':True,'continued_runs':4,'steps_per_run':1024,'global_steps_per_run':5120,'optimizer_state_continuation_verified':True,'positive_schedule_floor_verified':True,'seed_pairs_colocated_distinct_GPUs':True,'development_cells':120,'statistics_sha256':sha(root/'statistics.json'),'source_sha256':sha(root/'source-sha256.json'),'scope':'Reused development only; no untouched confirmation claim.'})
    print('CONTINUATION_INDEPENDENT_AUDIT_PASSED',flush=True)

if __name__=='__main__':audit(Path(sys.argv[1]))
