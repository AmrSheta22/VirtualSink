"""Slurm-only forward diagnostic. No optimizer, training, test set or tuning."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import time
import torch
from run_value_diffusion import write,verify_source,verify_identity,gpu_setup,datasets,prepare
from run_diffusion_warmstart import score,configure_case_diffusion
from virtualsink.uptraining.query_rerank import configure_rerank,configure_joint_rerank
from virtualsink.uptraining.native import set_diffusion,load_native
from virtualsink.uptraining.frozen_prefix import install_frozen_prefix,prefix_digest
from virtualsink.uptraining.data import sha256
from query_rerank_probe import validate_probe,materialize,content_hash


def load_diagnostic(root,case,plan,identity):
    model=load_native(identity['manifest']['model_path'],plan['chunk_size']).cuda()
    pairs=[(k.cuda(),v.cuda()) for k,v in torch.load(root/'frozen-prefix.pt',map_location='cpu')]
    install_frozen_prefix(model,pairs,case['capacity'],position_capacity=128)
    configure_case_diffusion(model,case)
    model.requires_grad_(False);model.eval()
    assert prefix_digest(model)==identity['prefix_tensor_sha256']
    return model


def preflight(root):
    prepare(root);plan=verify_source(root);identity=verify_identity(root)
    canonical=torch.load(root/'canonical-prefix.pt',map_location='cpu')
    captured=torch.load(root/'frozen-prefix.pt',map_location='cpu')
    assert all(torch.equal(a,b) for x,y in zip(canonical,captured) for a,b in zip(x,y))
    shutil.copyfile(root/'canonical-prefix.pt',root/'frozen-prefix.pt')
    assert sha256(root/'frozen-prefix.pt')==plan['canonical_prefix_file_sha256']
    identity['prefix_file_sha256']=sha256(root/'frozen-prefix.pt');write(root/'identity.json',identity)
    gpu_setup(1729);model=load_diagnostic(root,plan['cases'][0],plan,identity)
    ids=datasets(plan,identity['manifest'])['train'][2][None].cuda()
    with torch.no_grad():
        expected=model.model(ids).last_hidden_state
        configure_rerank(model,eta=0.)
        actual=model.model(ids).last_hidden_state
        assert torch.equal(actual,expected)
        configure_rerank(model,eta=.1,bridges=8,parents=4)
        assert torch.isfinite(model.model(ids).last_hidden_state).all()
        joint_gate={}
        if plan.get('joint_normalization'):
            configure_joint_rerank(model,candidate_mode='full')
            full=model.model(ids).last_hidden_state[0]
            configure_rerank(model,enabled=False)
            for layer in model.model.layers:layer.self_attn.window_size=247
            wide=model.model(ids).last_hidden_state[0]
            max_logit=0.;max_ce=0.
            from torch.nn import functional as F
            for start in range(0,511,32):
                end=min(start+32,511)
                a=model.lm_head(full[start:end]);b=model.lm_head(wide[start:end])
                max_logit=max(max_logit,(a-b).abs().max().item())
                ca=F.cross_entropy(a,ids[0,start+1:end+1],reduction='none')
                cb=F.cross_entropy(b,ids[0,start+1:end+1],reduction='none')
                max_ce=max(max_ce,(ca-cb).abs().max().item())
                torch.testing.assert_close(a,b,atol=.003,rtol=.0001)
            if max_ce>=.003:raise ValueError('full-candidate joint/wide CE gate failed')
            for layer in model.model.layers:layer.self_attn.window_size=124
            configure_joint_rerank(model)
            assert torch.isfinite(model.model(ids).last_hidden_state).all()
            joint_gate=dict(joint_full_wide_passed=True,joint_full_max_logit=max_logit,joint_full_max_ce=max_ce)
    assert prefix_digest(model)==identity['prefix_tensor_sha256']
    identity['rerank_gate']=dict(passed=True,eta0_bitwise=True,finite_forward=True,**joint_gate)
    write(root/'identity.json',identity);print('QUERY_RERANK_GATE_PASSED',flush=True)


@torch.no_grad()
def run(root,index,attempt):
    plan=verify_source(root);identity=verify_identity(root);case=plan['cases'][index]
    folder=root/'results'/case['id']/f'attempt-{attempt}';folder.mkdir(parents=True,exist_ok=False)
    try:
        gpu_setup(1729);model=load_diagnostic(root,case,plan,identity)
        probe=json.loads((root/'probe.json').read_text());assert validate_probe(probe)
        assert content_hash(probe)==plan['probe_content_sha256']
        write(folder/'config.json',dict(case=case,plan_sha256=sha256(root/'plan.json'),
            identity_sha256=sha256(root/'identity.json'),source_manifest_sha256=sha256(root/'source-sha256.json'),
            parameter_count=sum(p.numel() for p in model.parameters()),trainable_parameters=0,
            optimizer_updates=0,job=os.environ['SLURM_JOB_ID'],node=os.uname().nodename))
        data=datasets(plan,identity['manifest']);coverage=[];rows=[];missing=[];timings=[]
        current={};observed=[]
        def observer(layer,positions,candidates,weights,gates):
            # Only final chunk is relevant; Python callback ordinal avoids GPU
            # synchronization just to inspect a chunk's positions.
            current['chunks']+=1
            if current['chunks']%((plan['seq_len']+plan['chunk_size']-1)//plan['chunk_size']):return
            c=candidates[0,:,-1].cpu();w=weights[0,:,-1].cpu()
            source=current['group']['label_position'];g=current['group']
            item=dict(layer=layer,source_covered_by_head=(c==source).any(-1).tolist(),
                source_weight_by_head=(w*(c==source)).sum(-1).tolist(),
                fact_covered_by_head=((c>=g['fact_start'])&(c<g['fact_end'])).any(-1).tolist(),
                candidate_count_by_head=(c>=0).sum(-1).tolist(),
                remote_mass_by_head=w.sum(-1).tolist(),physical_gate_by_head=gates[0,:,-1].cpu().tolist())
            if current.get('truth')==0:
                item.update(candidates_by_head=c.tolist(),candidate_weights_by_head=w.tolist())
            observed.append(item)
        def configure(group=None):
            configure_rerank(model,enabled=False)
            set_diffusion(model,case['hops'],case['alpha'])
            if case.get('routing',case['method'] in ('query_rerank','oracle_source')):
                setter=configure_joint_rerank if case.get('normalization')=='joint' else configure_rerank
                extra=dict(candidate_mode=case.get('candidate_mode','paths')) if case.get('normalization')=='joint' else dict(eta=.1)
                setter(model,bridges=8,parents=4,**extra,
                    observer=observer if group is not None and current.get('control')=='retrieval' else None,
                    oracle_span=(group['fact_start'],group['fact_end']) if group is not None and case['method']=='oracle_source' else None)
        configure()
        validation=score(model,data['validation'],plan['diagnostic_validation_indices'],plan['chunk_size'])
        targets=torch.tensor(probe['candidates'],device='cuda');began=time.monotonic();count=0
        def predict(ids,group,control,truth):
            nonlocal count,observed
            current.update(group=group,chunks=0,control=control,truth=truth);observed=[];configure(group)
            torch.cuda.synchronize();started=time.monotonic()
            h=model.model(torch.tensor(ids,device='cuda')[None]).last_hidden_state[:,-1]
            logits=model.lm_head(h)[0].float();candidate=logits.index_select(0,targets)
            cp=candidate.log_softmax(-1);fp=logits.log_softmax(-1).index_select(0,targets)
            if not torch.isfinite(cp).all() or not torch.isfinite(fp).all():raise FloatingPointError('nonfinite probe logits')
            result=(candidate.argmax().item(),cp.cpu().tolist(),fp.cpu().tolist())
            torch.cuda.synchronize();timings.append(time.monotonic()-started);count+=1
            if observed:
                assert len(observed)==24
                coverage.append(dict(group=group['id'],control=control,truth=truth,layers=observed))
            write(folder/'progress.json',dict(forwards=count,total_forwards=272,elapsed_seconds=time.monotonic()-began,method=case['method']))
            if count%8==0:print('PROBE_PROGRESS',case['method'],count,'seconds',round(time.monotonic()-began,2),flush=True)
            return result
        for group in probe['groups']:
            _,mp,mf=predict(materialize(probe,group,0,'missing'),group,'missing',None)
            missing.append(dict(group=group['id'],candidate_log_probs=mp,full_log_probs=mf))
            for truth in range(8):
                for control in ('retrieval','near'):
                    choice,cp,fp=predict(materialize(probe,group,truth,control),group,control,truth)
                    rows.append(dict(group=group['id'],distance=group['distance'],truth=truth,control=control,
                        correct=int(choice==truth),candidate_log_probs=cp,target_log_prob=fp[truth],
                        candidate_gain_over_missing=cp[truth]-mp[truth],full_gain_over_missing=fp[truth]-mf[truth]))
        near=[r for r in rows if r['control']=='near'];near_accuracy=statistics.mean(r['correct'] for r in near)
        summaries={}
        for distance in probe['distances']:
            subset=[r for r in rows if r['control']=='retrieval' and r['distance']==distance]
            summaries[str(distance)]=dict(correct=sum(r['correct'] for r in subset),total=len(subset),
                accuracy=statistics.mean(r['correct'] for r in subset),
                candidate_gain=statistics.mean(r['candidate_gain_over_missing'] for r in subset))
        assert prefix_digest(model)==identity['prefix_tensor_sha256']
        torch.save({n:v.cpu() for n,v in model.state_dict().items() if 'frozen_sink_' in n},folder/'final-prefix.pt')
        write(folder/'retrieval.json',dict(rows=rows,missing=missing,near_accuracy=near_accuracy,qualified=near_accuracy>=.75,distance_results=summaries))
        write(folder/'coverage.json',coverage)
        write(folder/'complete.json',dict(case=case,forwards=count,optimizer_updates=0,validation=validation,
            near_accuracy=near_accuracy,qualified=near_accuracy>=.75,distance_results=summaries,
            median_forward_seconds=statistics.median(timings),elapsed_seconds=time.monotonic()-began,
            initial_prefix_sha256=identity['prefix_tensor_sha256'],final_prefix_sha256=prefix_digest(model),
            files={n:sha256(folder/n) for n in ('retrieval.json','coverage.json','final-prefix.pt','config.json')},
            plan_sha256=sha256(root/'plan.json'),identity_sha256=sha256(root/'identity.json'),
            source_manifest_sha256=sha256(root/'source-sha256.json'),
            scope='Forward-only diagnostic. Oracle uses source positions only and is not a deployable method. No held-out test or optimizer updates.'))
        print('QUERY_RERANK_COMPLETE',case['method'],summaries,flush=True)
    except BaseException as exc:
        write(folder/'FAILED.json',dict(type=type(exc).__name__,message=str(exc),case=case));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--index',type=int,default=0);p.add_argument('--attempt',type=int,default=1);a=p.parse_args()
    preflight(a.root) if a.action=='prepare' else run(a.root,a.index,a.attempt)
