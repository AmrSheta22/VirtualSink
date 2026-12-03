"""Bounded diagnosis of a completed checkpoint's mixed-path numerical failure.

Read-only to original release/checkpoints. No retraining or tolerance changes.
"""
import argparse,json,hashlib,time,os
from pathlib import Path
import numpy as np
import torch
from run_prefix_kv import load,add_memory,ASSETS,sha,write
from virtualsink.uptraining.prefix_kv import PrefixKVDecoder
from streaming_llm.pos_shift.modify_gpt_neox import enable_gpt_neox_pos_shift_attention
from streaming_llm.kv_cache import StartRecentKVCache


@torch.no_grad()
def main(root,source,arm):
    assert os.environ.get('SLURM_JOB_ID');torch.set_num_threads(4);torch.manual_seed(1729)
    for name,digest in json.loads((source/'source-sha256.json').read_text()).items():assert sha(source/'release'/name)==digest
    folder=source/'training'/arm
    checkpoint_sha=sha(folder/'final.pt');state=torch.load(folder/'final.pt',map_location='cpu');resume=torch.load(folder/'resume.pt',map_location='cpu')
    assert resume['step']==256 and all(torch.equal(state[n],p) for n,p in resume['memory'].items())
    model=add_memory(load(),folder,True);teacher=load();enable_gpt_neox_pos_shift_attention(teacher)
    pairs=[(l.attention.virtual_keys[None].detach().clone(),l.attention.virtual_values[None].detach().clone()) for l in model.gpt_neox.layers]
    past=tuple(pairs);cache=StartRecentKVCache(4,1020)
    with np.load(ASSETS/'data/pythia28-test.npz') as data:ids=torch.tensor(data['book000'][:1153],device='cuda')
    for layer in model.gpt_neox.layers:layer.attention.observe_virtual=False
    parallel=model(ids[None],use_cache=False).logits[0];repeat=model(ids[None],use_cache=False).logits[0]
    parallel_same=torch.equal(parallel,repeat);assert parallel_same
    del repeat
    decoder=PrefixKVDecoder(model);errors=[];digest=hashlib.sha256();cached_max=0.;started=time.monotonic();worst_vectors={}
    for i,t in enumerate(ids):
        reference=teacher(t.reshape(1,1),past_key_values=past,position_ids=torch.tensor([[past[0][0].shape[2]]],device='cuda'),use_cache=True)
        past=cache(reference.past_key_values);actual=decoder.step(t);expected=reference.logits[0,0]
        cached_max=max(cached_max,(actual-expected).abs().max().item())
        torch.testing.assert_close(actual,expected,atol=.003,rtol=.0001)
        digest.update(actual.cpu().numpy().tobytes())
        row={'prediction_zero_based':i,'max_logit':(actual-parallel[i]).abs().max().item(),'relative_l2':((actual-parallel[i]).norm()/parallel[i].norm()).item()}
        if i+1<len(ids):
            target=ids[i+1:i+2]
            for precision in ['fp32','fp64']:
                a=actual.double() if precision=='fp64' else actual;b=parallel[i].double() if precision=='fp64' else parallel[i]
                row['target_ce_error_'+precision]=abs(torch.nn.functional.cross_entropy(a[None],target).item()-torch.nn.functional.cross_entropy(b[None],target).item())
            if not worst_vectors or row['target_ce_error_fp32']>worst_vectors['error']:
                worst_vectors={'prediction':i,'error':row['target_ce_error_fp32'],'streaming':actual.cpu().clone()}
        errors.append(row)
        if (i+1)%128==0:
            write(root/'progress.json',{'predictions':i+1,'budget':1153,'elapsed_seconds':time.monotonic()-started,'cached_oracle_max':cached_max})
            print('DIAGNOSTIC',i+1,cached_max,flush=True)
    # Replay the identical streaming path once, checking every full vocabulary vector.
    first_sha=digest.hexdigest();decoder=PrefixKVDecoder(model);digest=hashlib.sha256()
    for i,t in enumerate(ids):
        actual=decoder.step(t);digest.update(actual.cpu().numpy().tobytes())
        if (i+1)%256==0:print('REPEAT',i+1,flush=True)
    assert digest.hexdigest()==first_sha
    worst=worst_vectors['prediction']
    for layer in model.gpt_neox.layers:layer.attention.observe_virtual=False
    truncated=model(ids[:worst+1][None],use_cache=False).logits[0,-1]
    gold=worst_vectors['streaming'].cuda();target=ids[worst+1:worst+2]
    prefix_probe={'prediction_zero_based':worst,'same_context_different_forward_length':True,
                  'full_vs_truncated_max_logit':(parallel[worst]-truncated).abs().max().item(),
                  'truncated_vs_streaming_max_logit':(gold-truncated).abs().max().item(),
                  'truncated_vs_streaming_ce_error':abs(torch.nn.functional.cross_entropy(gold[None],target).item()-torch.nn.functional.cross_entropy(truncated[None],target).item())}
    first_violation=next((x['prediction_zero_based'] for x in errors if x.get('target_ce_error_fp32',0)>=.001),None)
    result={'checkpoint_sha256':checkpoint_sha,'source_manifest_sha256':sha(source/'source-sha256.json'),'source_root':str(source),'arm':arm,
            'checkpoint_matches_step256_resume':True,'independent_cached_oracle_max_logit':cached_max,'cached_oracle_passed':True,
            'parallel_repeated_bitwise_equal':parallel_same,'streaming_repeated_full_vector_sha_equal':True,'streaming_sha256':first_sha,
            'mixed_path_original_gate_passed':max(x.get('target_ce_error_fp32',0) for x in errors)<.001 and max(x['max_logit'] for x in errors)<.01 and max(x['relative_l2'] for x in errors)<.001,
            'first_ce_violation_zero_based':first_violation,'maximum_ce_error_fp32':max(x.get('target_ce_error_fp32',0) for x in errors),
            'maximum_ce_error_fp64_logits_input':max(x.get('target_ce_error_fp64',0) for x in errors),'prefix_probe':prefix_probe,
            'errors':errors,'elapsed_seconds':time.monotonic()-started,
            'scope':'Diagnostic evidence only. Original .001 mixed-path CE gate remains unchanged and failures remain failures; no checkpoint qualification or scientific source edit.'}
    write(root/'complete.json',result);assert sha(folder/'final.pt')==checkpoint_sha
    print('BOUNDED_DIAGNOSTIC_COMPLETE',result['mixed_path_original_gate_passed'],result['maximum_ce_error_fp32'],first_violation,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--arm',default='joint-1729');a=p.parse_args();main(a.root,a.source,a.arm)
