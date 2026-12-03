"""Read-only diagnosis of a failed 1.4B cached gate; never qualifies checkpoints."""
import argparse,gc,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

@torch.no_grad()
def main(root,out):
    assert os.environ.get('SLURM_JOB_ID');torch.set_num_threads(4)
    sys.path[:0]=[str(root/'release/hpc'),str(root/'release/src')]
    import run_kv_model_scale as extension
    from streaming_llm.pos_shift.modify_gpt_neox import enable_gpt_neox_pos_shift_attention
    from streaming_llm.kv_cache import StartRecentKVCache
    from virtualsink.uptraining.prefix_kv import PrefixKVDecoder
    extension.experiment.verify_sources(root);load,setup=extension.bind(root)
    folder=root/'training/mixture-1024-1729';checkpoint=folder/'final.pt';before=sha(checkpoint)
    state=torch.load(checkpoint,map_location='cpu');resume=torch.load(folder/'resume.pt',map_location='cpu')
    assert resume['step']==1024 and state.keys()==resume['memory'].keys()
    assert all(torch.equal(state[k],resume['memory'][k]) for k in state)
    ids=np.load(extension.base.ASSETS/'data/pythia28-test.npz')['book000'][:1153]
    identity={'model':json.loads((root/'model.json').read_text()),'checkpoint_sha256':before,'final_equals_resume1024':True,'source_catalog_sha256':sha(root/'source-sha256.json'),'script_sha256':sha(__file__),'original_qualification_remains_failed':True,'purpose':'Unchanged full-logit .003/.0001 gate and repeatability diagnosis only; no optimization/admission/summary writes'}
    (out/'identity.json').write_text(json.dumps(identity,indent=2));del resume
    teacher=load();enable_gpt_neox_pos_shift_attention(teacher)
    past=tuple((state[f'gpt_neox.layers.{i}.attention.virtual_keys'][None].cuda(),state[f'gpt_neox.layers.{i}.attention.virtual_values'][None].cuda()) for i in range(24))
    cache=StartRecentKVCache(4,1020);reference=[];ref_sha=hashlib.sha256();started=time.monotonic()
    for i,t in enumerate(ids):
        result=teacher(torch.tensor([[int(t)]],device='cuda'),past_key_values=past,position_ids=torch.tensor([[past[0][0].shape[2]]],device='cuda'),use_cache=True)
        past=cache(result.past_key_values);value=result.logits[0,0];assert torch.isfinite(value).all();cpu=value.cpu();reference.append(cpu);ref_sha.update(cpu.numpy().tobytes())
        if (i+1)%256==0:print('REFERENCE',i+1,flush=True)
    del teacher,past,result,value,cpu;gc.collect();torch.cuda.empty_cache()
    model,_=setup(root);model.load_state_dict(state,strict=False);streams=[];first_stream=[]
    for repetition in range(2):
        decoder=PrefixKVDecoder(model);stream_sha=hashlib.sha256();violations=[];maximum=ce=rel=0.;bitwise=True
        for i,t in enumerate(ids):
            actual=decoder.step(torch.tensor(int(t),device='cuda'));expected=reference[i].cuda();assert torch.isfinite(actual).all()
            difference=(actual-expected).abs();maximum=max(maximum,float(difference.max()));rel=max(rel,float((actual-expected).norm()/expected.norm()))
            mask=difference>(.003+.0001*expected.abs())
            if bool(mask.any()):
                index=int((difference-(.003+.0001*expected.abs())).argmax());violations.append({'prediction':i,'count':int(mask.sum()),'worst_index':index,'actual':float(actual[index]),'reference':float(expected[index]),'absolute_error':float(difference[index]),'allowed_error':float(.003+.0001*expected[index].abs())})
            if i+1<len(ids):
                target=torch.tensor(ids[i+1:i+2],device='cuda');ce=max(ce,abs(float(torch.nn.functional.cross_entropy(actual[None],target))-float(torch.nn.functional.cross_entropy(expected[None],target))))
            cpu=actual.cpu();stream_sha.update(cpu.numpy().tobytes())
            if repetition==0:first_stream.append(cpu)
            else:bitwise=bitwise and torch.equal(cpu,first_stream[i])
            if (i+1)%256==0:
                (out/'progress.json').write_text(json.dumps({'phase':'student','repeat':repetition,'predictions':i+1,'violating_predictions':len(violations)}));print('STUDENT',repetition,i+1,'violations',len(violations),flush=True)
        streams.append({'repeat':repetition,'full_vocabulary_sha256':stream_sha.hexdigest(),'strict_cached_gate_passed':not violations,'maximum_logit_error':maximum,'maximum_relative_l2':rel,'maximum_target_ce_error':ce,'violations':violations,'bitwise_equal_to_first':bitwise if repetition else None})
        del decoder;gc.collect();torch.cuda.empty_cache()
    assert sha(checkpoint)==before
    result={**identity,'reference_sha256':ref_sha.hexdigest(),'streams':streams,'checkpoint_unchanged':True,'elapsed_seconds':time.monotonic()-started,'diagnostic_completion_is_not_checkpoint_qualification':True}
    (out/'complete.json').write_text(json.dumps(result,indent=2));print('DIAGNOSTIC_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.root,a.out)
