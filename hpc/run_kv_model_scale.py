"""Pythia-1.4B model-size extension of the frozen 410M diversity design.

Only model loading, architecture-sized prefix setup, model-specific initializer,
serial oracle residency and allocation limits differ. Scientific attention and
the repaired optimization loop are imported unchanged from the frozen parent.
"""
import argparse,gc,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM
import run_prefix_kv as base
import run_kv_factorial as factorial
import run_kv_scale as scale
import run_kv_diversity as experiment
from virtualsink.uptraining.prefix_kv import install,PrefixKVDecoder
from kv_factorial_plan import select_parameters
from kv_scale_recovery import finite_errors


def parameter_count(config,slots=4):
    return 2*config['num_hidden_layers']*config['hidden_size']*slots


@torch.no_grad()
def capture_parallel(model,ids):
    pairs=[None]*len(model.gpt_neox.layers);hooks=[]
    heads=model.config.num_attention_heads;head_size=model.config.hidden_size//heads
    def capture(index,attention):
        def hook(module,args,out):
            _,key,value=out.view(1,len(ids),heads,3*head_size).permute(0,2,1,3).chunk(3,-1)
            pairs[index]={'key':key[0].detach().cpu().clone(),'value':value[0].detach().cpu().clone()}
        return hook
    try:
        for i,layer in enumerate(model.gpt_neox.layers):hooks.append(layer.attention.query_key_value.register_forward_hook(capture(i,layer.attention)))
        model(ids[None],use_cache=False)
    finally:
        for hook in hooks:hook.remove()
    assert all(p is not None and torch.isfinite(p['key']).all() and torch.isfinite(p['value']).all() for p in pairs)
    return pairs


def bind(root):
    model=json.loads((root/'model.json').read_text())
    def load():
        return AutoModelForCausalLM.from_pretrained(model['path'],torch_dtype=torch.float32,local_files_only=True).cuda().eval()
    def setup(root,arm='frozen'):
        m=load();pairs=torch.load(root/'initial.pt',map_location='cpu')
        install(m,[(p['key'].cuda(),p['value'].cuda()) for p in pairs],1024)
        selected=select_parameters(m,arm);expected=parameter_count(m.config.to_dict())
        assert sum(p.numel() for p in selected)==(expected if arm=='joint' else expected//2 if arm in ['keys','values'] else 0)
        return m,selected
    for module in [base,factorial,scale,experiment]:module.load=load
    for module in [factorial,scale,experiment]:module.setup=setup
    scale.oracle=lambda r,checkpoint=None:serial_oracle(r,checkpoint,load,setup)
    def reproduction(r,index):
        base.write(r/'training'/experiment.cases()[index]['label']/'model-size-provenance.json',{'model':model,'comparison':'New architecture-sized prefix; no claim of equality to 410M tensors. Same anchor token IDs and parallel capture procedure.'})
    experiment.reproduction=reproduction
    experiment.budget=lambda r,phase:budget(r,phase)
    return load,setup


@torch.no_grad()
def serial_oracle(root,checkpoint,load,setup):
    """Official cached raw-key oracle, same inputs, one resident model at a time."""
    from streaming_llm.pos_shift.modify_gpt_neox import enable_gpt_neox_pos_shift_attention
    from streaming_llm.kv_cache import StartRecentKVCache
    initial=torch.load(root/'initial.pt',map_location='cpu')
    if checkpoint:
        state=torch.load(checkpoint,map_location='cpu')
        initial=[{'key':state[f'gpt_neox.layers.{i}.attention.virtual_keys'],'value':state[f'gpt_neox.layers.{i}.attention.virtual_values']} for i in range(len(initial))]
    ids=np.load(base.ASSETS/'data/pythia28-test.npz')['book000'][:1153]
    teacher=load();enable_gpt_neox_pos_shift_attention(teacher)
    past=tuple((p['key'][None].cuda(),p['value'][None].cuda()) for p in initial)
    cache=StartRecentKVCache(4,1020);reference=[]
    for i,t in enumerate(ids):
        out=teacher(torch.tensor([[int(t)]],device='cuda'),past_key_values=past,position_ids=torch.tensor([[past[0][0].shape[2]]],device='cuda'),use_cache=True)
        past=cache(out.past_key_values);value=out.logits[0,0];assert torch.isfinite(value).all();reference.append(value.cpu())
        if (i+1)%256==0:print('OFFICIAL_REFERENCE',i+1,flush=True)
    del teacher,past,out,value;gc.collect();torch.cuda.empty_cache()
    model,_=setup(root)
    if checkpoint:model.load_state_dict(state,strict=False)
    decoder=PrefixKVDecoder(model);observed=[];maximum=0.
    for i,t in enumerate(ids):
        value=decoder.step(torch.tensor(int(t),device='cuda'));ref=reference[i].cuda()
        maximum=max(maximum,finite_errors(value,ref)[0]);torch.testing.assert_close(value,ref,atol=.003,rtol=.0001);observed.append(value.cpu())
        if (i+1)%256==0:print('CACHED_ORACLE',i+1,maximum,flush=True)
    del decoder,value,ref;gc.collect();torch.cuda.empty_cache()
    for layer in model.gpt_neox.layers:layer.attention.observe_virtual=False
    parallel=model(torch.tensor(ids,device='cuda')[None],use_cache=False).logits[0]
    logit=relative=ce=0.
    for i,value in enumerate(observed):
        target=torch.tensor(ids[i+1:i+2],device='cuda') if i+1<len(ids) else None
        a,b,c=finite_errors(value.cuda(),parallel[i],target);logit=max(logit,a);relative=max(relative,b);ce=max(ce,c)
    result={'tokens':1153,'cached_oracle_passed':True,'cached_max_logit_error':maximum,'mixed_max_logit':logit,'mixed_relative_l2':relative,'mixed_max_target_ce':ce,'mixed_original_thresholds_passed':logit<.01 and relative<.001 and ce<.001,'prespecified_policy':'Cached official HF finite/all-logit .003/.0001 blocking; unchanged mixed .01/.001/.001 diagnostic only. Teacher/reference and student reside serially on GPU.'}
    del model,parallel;gc.collect();torch.cuda.empty_cache();return result


def initialize(root,load):
    """Capture parallel raw KV from identical training-only anchor token IDs."""
    if (root/'prepared.json').exists():return
    parent=Path(json.loads((root/'design.json').read_text())['parent_root']);metadata=json.loads((parent/'prepared.json').read_text())
    for name,digest in metadata['assets'].items():assert base.sha(name)==digest,name
    ids=np.memmap(metadata['cases'][0]['train_path'],dtype='<i8',mode='r')[:4].copy()
    model=load();pairs=capture_parallel(model,torch.tensor(ids,device='cuda'))
    torch.save(pairs,root/'initial.pt');base.write(root/'initializer.json',{'token_ids':ids.tolist(),'source':'same first four PG19 TRAIN token IDs as410M','capture':'original official HF parallel four-token forward; projected raw K/V before RoPE','parameters':sum(p[k].numel() for p in pairs for k in ['key','value']),'sha256':base.sha(root/'initial.pt')})
    del model,pairs;gc.collect();torch.cuda.empty_cache()
    metadata.update(model=json.loads((root/'model.json').read_text()),initial_sha256=base.sha(root/'initial.pt'),design_sha256=base.sha(root/'design.json'),short_book_reproduction_references={},initializer_provenance='model-specific official parallel capture of same training anchor, not410M tensors')
    for p in (root/'model').iterdir():
        if p.is_file():metadata['assets'][str(p)]=base.sha(p)
    metadata['assets'][str(root/'model.json')]=base.sha(root/'model.json')
    base.write(root/'prepared.json',metadata)


def budget(root,phase):
    # Reuse the paired-allocation accounting tested in the parent release.
    import kv_model_packed as packed
    if not packed.budget_record(root,phase):raise experiment.BudgetExhausted(phase)


def worker(root,phase,index):
    for policy in experiment.policies():
        if (root/(phase+'-BUDGET_EXHAUSTED.json')).exists():return
        subprocess.run([sys.executable,__file__,'cell','--root',str(root),'--phase',phase,'--index',str(index),'--policy',policy],check=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['gate','train','qualify','worker','cell','review','report']);p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int);p.add_argument('--phase');p.add_argument('--policy');a=p.parse_args()
    assert os.environ.get('SLURM_JOB_ID');experiment.verify_sources(a.root);torch.set_num_threads(4);load,setup=bind(a.root)
    if a.mode=='gate':
        initialize(a.root,load)
        # Require full deployment-length optimization, not merely a short forward.
        original=scale.language_loss;measure={'microbatches':0};started=time.monotonic();torch.cuda.reset_peak_memory_stats()
        m,selected=setup(a.root,'joint');before=base.memory_state(m);backbone=factorial.backbone_hash(m)
        m.gradient_checkpointing_enable();m.enable_input_require_grads();m.train()
        opt=torch.optim.AdamW([{'params':[v for n,v in m.named_parameters() if v.requires_grad and n.endswith('.virtual_keys')],'lr':1e-4},{'params':[v for n,v in m.named_parameters() if v.requires_grad and n.endswith('.virtual_values')],'lr':1e-3}],weight_decay=0.,foreach=False)
        data=np.memmap(experiment.metadata(a.root)['cases'][0]['train_path'],dtype='<i8',mode='r')
        for block in [1,2]:
            loss=original(m,torch.tensor(data[block*2048:(block+1)*2048].copy(),device='cuda')[None]);assert torch.isfinite(loss);(loss/2).backward();measure['microbatches']+=1
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in selected)
        torch.nn.utils.clip_grad_norm_(selected,1.,error_if_nonfinite=True);opt.step();after=base.memory_state(m)
        measure.update(seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),parameters=sum(v.numel() for v in selected),backbone_unchanged=factorial.backbone_hash(m)==backbone,changed_components={k:any(not torch.equal(v,before[n]) for n,v in after.items() if n.endswith('.virtual_'+k)) for k in ['keys','values']})
        assert measure['backbone_unchanged'] and all(measure['changed_components'].values());base.write(a.root/'feasibility.json',measure)
        del m,opt,selected,loss,data;gc.collect();torch.cuda.empty_cache()
        # Original gate also verifies natural-control parity and official cached oracle.
        experiment.gate(a.root)
    elif a.mode=='train':experiment.train(a.root,a.index)
    elif a.mode=='qualify':experiment.qualify(a.root,a.index)
    elif a.mode=='worker':worker(a.root,a.phase,a.index)
    elif a.mode=='cell':experiment.cell(a.root,a.phase,a.policy,a.index)
    elif a.mode=='review':experiment.review(a.root)
    else:experiment.report(a.root)


if __name__=='__main__':main()
