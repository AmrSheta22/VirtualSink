"""Explicit K80 execution port; original reader equations/source stay frozen.

Torch2.0.1/cu117 math-SDPA receives contiguous flattened batches; the absent
modern scale/context APIs are adapted without changing the default QK scale.
HF4.51.3 owns the same transformer/cache. Eager config avoids its >=2.1.1 SDPA
availability guard; every actual reader attention is replaced by the adapter.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import types

import torch


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_state_digest(base_file,adapter_file):
    """File preparation only: HF parameter order, no forward/model construction."""
    from safetensors.torch import load_file
    base=load_file(str(base_file));adapter=torch.load(adapter_file,map_location='cpu')
    names=['model.embed_tokens.weight']
    for i in range(24):
        stem=f'model.layers.{i}.'
        for p in ('q_proj','k_proj','v_proj'):names.extend([stem+'self_attn.'+p+'.weight',stem+'self_attn.'+p+'.bias'])
        names.append(stem+'self_attn.o_proj.weight')
        names.extend(stem+'mlp.'+p+'.weight' for p in ('gate_proj','up_proj','down_proj'))
        names.extend([stem+'input_layernorm.weight',stem+'post_attention_layernorm.weight'])
    names.extend(['model.norm.weight','lm_head.weight']);digest=hashlib.sha256()
    for name in names:
        value=adapter.get(name,base.get(name,base.get('model.embed_tokens.weight') if name=='lm_head.weight' else None))
        if value is None:raise ValueError('missing '+name)
        digest.update(name.encode());digest.update(value.float().contiguous().numpy().tobytes())
    return dict(shared_state_sha256=digest.hexdigest(),shared_tensors=len(names),adapter_tensors=len(adapter),
                adapter_sha256=sha(adapter_file),base_sha256=sha(base_file))


def math_compat(original):
    def compatible(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,scale=None,**kwargs):
        if kwargs:raise ValueError('unsupported SDPA options')
        if scale is not None and not math.isclose(scale,q.shape[-1]**-.5,rel_tol=0,abs_tol=1e-12):
            raise ValueError('only unchanged standard QK scaling is supported')
        leading=torch.broadcast_shapes(q.shape[:-2],k.shape[:-2],v.shape[:-2])
        qn,kn,d,dv=q.shape[-2],k.shape[-2],q.shape[-1],v.shape[-1]
        qq=q.expand(*leading,qn,d).contiguous().reshape(-1,qn,d)
        kk=k.expand(*leading,kn,d).contiguous().reshape(-1,kn,d)
        vv=v.expand(*leading,kn,dv).contiguous().reshape(-1,kn,dv)
        mask=None if attn_mask is None else attn_mask.expand(*leading,qn,kn).contiguous().reshape(-1,qn,kn)
        out=original(qq,kk,vv,attn_mask=mask,dropout_p=dropout_p,is_causal=is_causal)
        return out.reshape(*leading,qn,dv)
    compatible._reader_compat=True
    return compatible


def legacy_math():
    if not str(torch.__version__).startswith('2.0.1'):return
    import torch._dynamo as dynamo
    if not hasattr(torch,'compiler'):
        def disable(fn=None,recursive=True):
            # Native 2.0 APIs have the same recursive/skip-frame semantics.
            return (dynamo.disable if recursive else dynamo.skip)(fn)
        torch.compiler=types.SimpleNamespace(disable=disable,is_compiling=dynamo.is_compiling)
    if not hasattr(torch,'float8_e4m3fn'):
        # HF4.51 imports an FP8 registry unconditionally. An opaque non-dtype
        # permits that unused registry, but tensor construction with it fails.
        # No alias to a supported dtype, FP8 kernel or quantization is supplied.
        torch.float8_e4m3fn=object()
    import torch.nn.functional as functional
    if getattr(functional.scaled_dot_product_attention,'_reader_compat',False):return
    functional.scaled_dot_product_attention=math_compat(functional.scaled_dot_product_attention)
    module=types.ModuleType('torch.nn.attention')
    module.SDPBackend=types.SimpleNamespace(MATH='math')
    module.sdpa_kernel=lambda backends:torch.backends.cuda.sdp_kernel(enable_flash=False,enable_math=True,enable_mem_efficient=False)
    sys.modules['torch.nn.attention']=module;torch.nn.attention=module


def configure():
    torch.manual_seed(1729);torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True


def assets(root,device):
    import transformers
    from transformers import Qwen2Config,Qwen2ForCausalLM
    from transformers.models.qwen2 import modeling_qwen2
    from safetensors.torch import load_file
    from ppr_hf_reference import shared_state_digest
    from run_ppr_swa_reader import prefix_digest
    plan=json.loads((root/'protocol.json').read_text())
    for name,digest in json.loads((root/'source-sha256.json').read_text()).items():
        if sha(root/'release'/name)!=digest:raise ValueError('port source changed: '+name)
    if transformers.__version__!='4.51.3' or sha(modeling_qwen2.__file__)!=plan['hf_engine_sha256']:
        raise ValueError('HF engine changed')
    for name,item in plan['asset_files'].items():
        if sha(Path(item['path']))!=item['sha256']:raise ValueError('asset changed: '+name)
    parent=Path(plan['parent_root'])
    for name,digest in plan['parent_hashes'].items():
        if sha(parent/name)!=digest:raise ValueError('input evidence changed: '+name)
    cfg=Qwen2Config(**json.loads(Path(plan['asset_files']['config']['path']).read_text()))
    cfg._attn_implementation='eager' if device=='cuda' else 'sdpa'
    model=Qwen2ForCausalLM(cfg).float().eval().requires_grad_(False)
    state=load_file(plan['asset_files']['base']['path'])
    if cfg.tie_word_embeddings and 'lm_head.weight' not in state:state['lm_head.weight']=state['model.embed_tokens.weight']
    model.load_state_dict(state,strict=True);del state
    adapter=torch.load(plan['asset_files']['adapter']['path'],map_location='cpu')
    expected={name for name in model.state_dict() if '.self_attn.' in name}
    if set(adapter)!=expected:raise ValueError('attention adapter tensor set differs')
    result=model.load_state_dict(adapter,strict=False);del adapter
    if result.unexpected_keys or set(result.missing_keys)&expected:raise ValueError('adapter load mismatch')
    identity=dict(shared_state_sha256=shared_state_digest(model),shared_hf_state_tensors=len(model.state_dict()),
                  checkpoint_origin='Bibalex r3 wider-SWA seed1729; user-authorized replacement of inaccessible MOHESR checkpoint')
    pairs=torch.load(plan['asset_files']['prefix']['path'],map_location='cpu')
    if any(p.dtype!=torch.float32 for p in model.parameters()) or any(t.dtype!=torch.float32 for pair in pairs for t in pair):
        raise ValueError('this reader requires real FP32 weights and sinks; no unsupported dtype may be used')
    if identity['shared_state_sha256']!=plan['hf_shared_state_sha256'] or prefix_digest(pairs)!=plan['prefix_sha256']:
        raise ValueError('shared state or original sink identity mismatch')
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(parent/'tokenizer.json'));data=json.loads((parent/'development.json').read_text())
    return plan,data,tokenizer,model.to(device),identity,[(k.to(device),v.to(device)) for k,v in pairs]


def synthetic_outputs(model,pairs):
    from ppr_hf_reference import HFDecoder
    from ppr_sparse_reader import ReaderState,install_reader,ARMS
    state=ReaderState();install_reader(model,pairs,state)
    state.reset('local',256,(0,1),(1,33));state.phase='context'
    ids=[(137*i+19)%10000+100 for i in range(256)]
    base=HFDecoder(model);base.run(ids);outputs={};errors={}
    for arm in ARMS:
        state.reset(arm,256,(0,1),(1,33));parallel=base.fork().run([43,44,45],True)
        state.reset(arm,256,(0,1),(1,33));fork=base.fork()
        for token in (43,44,45):cached=fork.run([token],True)
        torch.testing.assert_close(cached,parallel,atol=1e-4,rtol=1e-4)
        outputs[arm]=parallel.detach().cpu().numpy();errors[arm]=float((cached-parallel).abs().max())
    return outputs,errors


def main(root,action):
    import numpy as np
    configure();legacy_math()
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from run_ppr_swa_reader import write
    if action=='reference':
        if str(torch.__version__)!='2.6.0+cu124':raise ValueError('CPU reference must use original Torch2.6 runtime')
        with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
            plan,_,_,model,identity,pairs=assets(root,'cpu');out,errors=synthetic_outputs(model,pairs)
        np.savez_compressed(root/'cpu-reference.npz',**out)
        write(root/'cpu-reference.json',dict(torch=str(torch.__version__),device='cpu',identity=identity,
            fixture_sha256=sha(root/'cpu-reference.npz'),cache_errors=errors,scientific_cases=0))
        print('CPU26_FULL_MODEL_REFERENCE_COMPLETE',flush=True);return
    if str(torch.__version__)!='2.0.1+cu117' or not torch.cuda.is_available():raise ValueError('K80 Torch2.0.1/cu117 required')
    if 'sm_37' not in torch.cuda.get_arch_list():raise ValueError('binary lacks K80 support')
    with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
        loaded=assets(root,'cuda');plan,data,tokenizer,model,identity,pairs=loaded
        out,errors=synthetic_outputs(model,pairs)
        ref=json.loads((root/'cpu-reference.json').read_text())
        if sha(root/'cpu-reference.npz')!=ref['fixture_sha256']:raise ValueError('CPU reference changed')
        comparisons={}
        with np.load(root/'cpu-reference.npz',allow_pickle=False) as reference:
            for arm,actual in out.items():
                a=torch.from_numpy(actual);b=torch.from_numpy(reference[arm]);delta=(a-b).abs()
                torch.testing.assert_close(a,b,atol=1e-4,rtol=1e-4)
                if int(a.argmax())!=int(b.argmax()):raise ValueError('CPU/GPU synthetic argmax mismatch')
                comparisons[arm]=dict(allclose=True,max_abs=float(delta.max()),argmax_match=True)
        write(root/'port-gate.json',dict(passed=True,cpu_gpu=comparisons,cache_errors=errors,
            torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),arch_list=torch.cuda.get_arch_list(),
            source_checkpoint=identity,scientific_cases=0,atol=1e-4,rtol=1e-4))
        print('K80_FULL_MODEL_CPU26_PARITY_PASSED',flush=True)
        import run_ppr_swa_reader as runner
        # The shared reader/score/report source is unchanged; replace only the
        # unavailable cluster-specific asset loader and synthetic startup gate.
        runner.load=lambda experiment_root:loaded
        runner.cache_gate=lambda hf,state:dict(passed=True,port_gate_sha256=sha(root/'port-gate.json'),max_logit_error=errors)
        runner.run(root)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('reference','run'));p.add_argument('--root',type=Path,required=True)
    args=p.parse_args()
    try:main(args.root,args.action)
    except BaseException as exc:
        (args.root/'PORT-FAILED.json').write_text(json.dumps(dict(action=args.action,type=type(exc).__name__,
            message=str(exc),torch=str(torch.__version__)),indent=2)+'\n')
        raise
