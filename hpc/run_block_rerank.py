"""Block-routing diagnostic and paired core-attention budget benchmark."""
import argparse
import json
from pathlib import Path
import statistics
import time
import torch
from torch.nn import functional as F
import run_query_rerank as common
from run_value_diffusion import write,verify_source,verify_identity,gpu_setup,datasets
from virtualsink.uptraining.query_rerank import configure_rerank,configure_joint_rerank,rerank_attention,attention_matmul_budget
from virtualsink.uptraining.frozen_prefix import frozen_scores,prefix_digest
from virtualsink.uptraining.alternating_windows import rotate
from virtualsink.uptraining.qwen import sink_attention
from virtualsink.uptraining.data import sha256


@torch.no_grad()
def preflight(root):
    common.preflight(root);plan=verify_source(root);identity=verify_identity(root);gpu_setup(1729)
    model=common.load_diagnostic(root,plan['cases'][0],plan,identity)
    ids=datasets(plan,identity['manifest'])['train'][2][None].cuda()
    configure_joint_rerank(model,candidate_mode='adjacent')
    split=model.model(ids).last_hidden_state[0]
    configure_rerank(model,enabled=False)
    for layer in model.model.layers:layer.self_attn.window_size=156
    native=model.model(ids).last_hidden_state[0]
    max_logit=0.;max_ce=0.
    for start in range(0,511,32):
        end=min(start+32,511);a=model.lm_head(split[start:end]);b=model.lm_head(native[start:end])
        max_logit=max(max_logit,(a-b).abs().max().item())
        ca=F.cross_entropy(a,ids[0,start+1:end+1],reduction='none');cb=F.cross_entropy(b,ids[0,start+1:end+1],reduction='none')
        max_ce=max(max_ce,(ca-cb).abs().max().item());torch.testing.assert_close(a,b,atol=.003,rtol=.0001)
    assert max_ce<.003
    for layer in model.model.layers:layer.self_attn.window_size=124
    a=model.model.layers[0].self_attn
    x=model.model.layers[0].input_layernorm(model.model.embed_tokens(ids))
    q,k,v=[p(x).view(1,512,-1,a.head_dim).transpose(1,2) for p in (a.q_proj,a.k_proj,a.v_proj)]
    sl,sv=frozen_scores(a,q);positions=torch.arange(512,device=q.device);groups=a.heads//a.kv_heads
    q=rotate(q,positions,a.rope_theta);k=rotate(k,positions,a.rope_theta).repeat_interleave(groups,1);v=v.repeat_interleave(groups,1)
    tensors=dict(q=q.cpu(),k=k.cpu(),v=v.cpu(),sink_logits=sl.cpu(),sink_values=sv.cpu())
    torch.save(tensors,root/'benchmark-inputs.pt')
    dummy=v.new_zeros(sv.shape);bias=v.new_zeros(sv.shape[:2])
    functions={
        'native_swa156':lambda:sink_attention(q,k,v,dummy,bias,32,False,156,sv,sink_logits=sl),
        'split_adjacent156':lambda:rerank_attention(q,k,v,sl,sv,124,32,None,8,4,normalization='joint',candidate_mode='adjacent'),
        'shared_block156':lambda:rerank_attention(q,k,v,sl,sv,124,32,None,8,4,normalization='joint',candidate_mode='block')}
    for f in functions.values():f()
    samples={n:[] for n in functions};memory={n:[] for n in functions};names=list(functions)
    for round_index in range(5):
        order=names if round_index%2==0 else list(reversed(names))
        for name in order:
            torch.cuda.synchronize();baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
            started=time.monotonic()
            for repeat in range(3):functions[name]()
            torch.cuda.synchronize();samples[name].append((time.monotonic()-started)/3)
            memory[name].append(torch.cuda.max_memory_allocated()-baseline)
    budget=attention_matmul_budget(512,124,32,32)
    benchmark=dict(inputs_sha256=sha256(root/'benchmark-inputs.pt'),input_source='pinned train block2, pretrained layer0, fixed frozen prefix',
        shape=list(q.shape),window=124,remote_width=32,chunk_size=32,sinks=4,matmul_budget=budget,
        core_matmul_flops=2*q.shape[0]*q.shape[1]*q.shape[-1]*(budget['qk_dots_per_head']+budget['av_dots_per_head']),
        samples_seconds=samples,median_seconds={n:statistics.median(s) for n,s in samples.items()},
        peak_extra_allocated_bytes=memory,
        scope='One K80 allocation, identical precomputed Q/K/V/sink tensors; excludes QKV/O projections and FFN. Three calls per sample, five alternating-order rounds. Block selection overhead included in measured wall time but excluded from the equal attention dot-product count. Native SWA timing provided to avoid attributing split-backend overhead to standard SWA.')
    write(root/'budget-benchmark.json',benchmark)
    assert prefix_digest(model)==identity['prefix_tensor_sha256']
    identity['block_gate']=dict(passed=True,adjacent_native156_passed=True,max_logit=max_logit,max_ce=max_ce,
        benchmark_sha256=sha256(root/'budget-benchmark.json'),benchmark_inputs_sha256=sha256(root/'benchmark-inputs.pt'))
    write(root/'identity.json',identity)
    print('BLOCK_BUDGET_GATE_PASSED',max_logit,max_ce,'core_flops',benchmark['core_matmul_flops'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--index',type=int,default=0);p.add_argument('--attempt',type=int,default=1);a=p.parse_args()
    preflight(a.root) if a.action=='prepare' else common.run(a.root,a.index,a.attempt)
