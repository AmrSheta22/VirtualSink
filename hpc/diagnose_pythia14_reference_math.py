"""Read-only controlled decoder arithmetic diagnostic; never qualifies a release."""
import argparse,gc,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from reference_math_prefix import ReferenceMathPrefixDecoder


@torch.no_grad()
def main(root,out):
    assert os.environ.get('SLURM_JOB_ID');torch.set_num_threads(4)
    import run_kv_model_scale as extension
    from streaming_llm.pos_shift.modify_gpt_neox import enable_gpt_neox_pos_shift_attention
    from streaming_llm.kv_cache import StartRecentKVCache
    from kv_scale_recovery import finite_errors
    extension.experiment.verify_sources(root);load,setup=extension.bind(root)
    checkpoint=root/'training/mixture-1024-1729/final.pt';digest=extension.base.sha(checkpoint)
    state=torch.load(checkpoint,map_location='cpu');ids=np.load(extension.base.ASSETS/'data/pythia28-test.npz')['book000'][:1153]
    teacher=load();enable_gpt_neox_pos_shift_attention(teacher)
    past=tuple((state[f'gpt_neox.layers.{i}.attention.virtual_keys'][None].cuda(),state[f'gpt_neox.layers.{i}.attention.virtual_values'][None].cuda()) for i in range(24))
    cache=StartRecentKVCache(4,1020);reference=[];started=time.monotonic()
    for i,t in enumerate(ids):
        value=teacher(torch.tensor([[int(t)]],device='cuda'),past_key_values=past,position_ids=torch.tensor([[past[0][0].shape[2]]],device='cuda'),use_cache=True)
        past=cache(value.past_key_values);assert torch.isfinite(value.logits).all();reference.append(value.logits[0,0].cpu())
        if (i+1)%256==0:print('REFERENCE',i+1,flush=True)
    del teacher,past,value;gc.collect();torch.cuda.empty_cache()
    model,_=setup(root);model.load_state_dict(state,strict=False)
    decoder=ReferenceMathPrefixDecoder(model,probe_positions=[0,512,1005,1139]);maximum=ce=0.;violations=[]
    for i,t in enumerate(ids):
        actual=decoder.step(torch.tensor(int(t),device='cuda'));ref=reference[i].cuda()
        a,_,c=finite_errors(actual,ref,torch.tensor(ids[i+1:i+2],device='cuda') if i+1<len(ids) else None)
        maximum=max(maximum,a);ce=max(ce,c)
        if not torch.allclose(actual,ref,atol=.003,rtol=.0001):violations.append(i)
        if (i+1)%256==0:print('COMBINED_STUDENT',i+1,'max_error',maximum,'violations',violations,flush=True)
    result=dict(checkpoint_sha256=digest,checkpoint_unchanged=extension.base.sha(checkpoint)==digest,
        tokens=len(ids),maximum_logit_error=maximum,maximum_target_ce_error=ce,strict_gate_passed=not violations,
        violations=violations,attention_same_input_probes=decoder.math_probes,seconds=time.monotonic()-started,
        original_failure_preserved=True,diagnostic_not_qualification=True)
    extension.base.write(out/'complete.json',result);assert not violations
    print('ARITHMETIC_DIAGNOSIS',json.dumps({k:v for k,v in result.items() if k!='attention_same_input_probes'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.root,a.out)
