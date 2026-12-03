"""Weak permanent diffusion and fixed-layer selection with predeclared diagnostics."""
import argparse
import json
from pathlib import Path
import shutil

import torch

from run_value_diffusion import write,verify_source,verify_identity,gpu_setup,datasets,prepare
from run_diffusion_warmstart import trial,load_case,configure_case_diffusion,score
from virtualsink.uptraining.native import set_diffusion
from virtualsink.uptraining.alternating_windows import rotate
from virtualsink.uptraining.frozen_prefix import frozen_scores,prefix_digest
from virtualsink.uptraining.diffusion_diagnostics import transport_statistics
from virtualsink.uptraining.data import sha256
from weak_diffusion_probe import materialize,validate_probe,content_hash


@torch.no_grad()
def evaluate_probe(model,probe,near_only=False):
    validate_probe(probe);model.eval();rows=[]
    candidates=torch.tensor(probe['candidates'],device='cuda')
    def predict(ids):
        h=model.model(torch.tensor(ids,device='cuda')[None]).last_hidden_state[:,-1]
        logits=model.lm_head(h)[0].float()
        c=logits.index_select(0,candidates)
        return c.argmax().item(),c.log_softmax(-1).cpu().tolist(),logits.log_softmax(-1).index_select(0,candidates).cpu().tolist()
    for group in probe['groups']:
        _,missing,_=predict(materialize(probe,group,0,'missing'))
        for truth in range(8):
            if not near_only:
                choice,prob,full=predict(materialize(probe,group,truth,'retrieval'))
                rows.append(dict(group=group['id'],distance=group['distance'],truth=truth,control='retrieval',
                    correct=int(choice==truth),candidate_log_probs=prob,target_log_prob=full[truth],
                    correct_logprob_gain_over_missing=prob[truth]-missing[truth]))
            choice,prob,full=predict(materialize(probe,group,truth,'near'))
            rows.append(dict(group=group['id'],distance=group['distance'],truth=truth,control='near',
                correct=int(choice==truth),candidate_log_probs=prob,target_log_prob=full[truth]))
    near=[r for r in rows if r['control']=='near'];near_accuracy=sum(r['correct'] for r in near)/len(near)
    distances={}
    for d in probe['distances']:
        group=[r for r in rows if r['control']=='retrieval' and r['distance']==d]
        if group:distances[str(d)]=dict(correct=sum(r['correct'] for r in group),total=len(group),
            accuracy=sum(r['correct'] for r in group)/len(group),
            mean_correct_logprob_gain_over_missing=sum(r['correct_logprob_gain_over_missing'] for r in group)/len(group))
    return dict(probe_sha256=content_hash(probe),near_accuracy=near_accuracy,qualified=near_accuracy>=.75,
        distance_results=distances,rows=rows,
        scope='Paired eight-choice source interventions at512tokens, no benchmark-specific training; beyond a single window is not beyond the stacked model receptive field.')


@torch.no_grad()
def diagnose(model,data,plan):
    records=[];handles=[];active_block=[None]
    baseline=next(c for c in plan['cases'] if c['method']=='frozen_swa')
    configure_case_diffusion(model,baseline)
    def inspect(index,a,inputs):
        z=inputs[0];b,t,_=z.shape
        q,k,v=[p(z).view(b,t,-1,a.head_dim).transpose(1,2) for p in (a.q_proj,a.k_proj,a.v_proj)]
        positions=torch.arange(t,device=z.device);groups=a.heads//a.kv_heads
        qr=rotate(q,positions,a.rope_theta);kr=rotate(k,positions,a.rope_theta).repeat_interleave(groups,1)
        v=v.repeat_interleave(groups,1)
        scores=(qr@kr.transpose(-1,-2))*a.head_dim**-.5
        allowed=(positions[None,:]<=positions[:,None])&(positions[None,:]>positions[:,None]-a.window_size)
        scores=scores.masked_fill(~allowed,-torch.inf);p=scores.softmax(-1)
        stats=transport_statistics(p,v,a.window_size)
        sink,sv=frozen_scores(a,q);joint=torch.cat((scores,sink),-1).softmax(-1)
        gate=joint[...,:t].sum(-1)[...,None];source=joint[...,t:]@sv
        one=p@v;two=p@one;anchor=gate*one+source
        def projected(x):return a.o_proj(x.transpose(1,2).reshape(b,t,-1))
        reference=projected(anchor);scale=reference.square().mean().sqrt().clamp_min(1e-30)
        stats['projected_update_changes']=[dict(eta=eta,
            relative_rms=(projected(gate*((1-eta)*one+eta*two)+source)-reference).square().mean().sqrt().div(scale).item())
            for eta in [.05,.1,.25]]
        records.append(dict(block=active_block[0],layer=index,physical_window=a.window_size,statistics=stats))
    for i,layer in enumerate(model.model.layers):
        handles.append(layer.self_attn.register_forward_pre_hook(lambda a,x,index=i:inspect(index,a,x)))
    try:
        for block in plan['diagnostic_validation_indices']:
            active_block[0]=block
            model.model(data['validation'][block][None].cuda())
    finally:
        for handle in handles:handle.remove()
    indices=plan['diagnostic_validation_indices'];base=score(model,data['validation'],indices,plan['chunk_size'])
    ablations=[]
    for i in range(len(model.model.layers)):
        configure_case_diffusion(model,dict(method='single_layer',hops=2,alpha=.9,diffusion_layers=[i]))
        result=score(model,data['validation'],indices,plan['chunk_size'])
        ablations.append(dict(layer=i,eta=.1,validation=result,ce_change=result['ce']-base['ce']))
    sweep=[]
    for eta in [.05,.1,.25]:
        configure_case_diffusion(model,dict(method='diagnostic_sweep',hops=2,alpha=1-eta,diffusion_layers=list(range(len(model.model.layers)))))
        result=score(model,data['validation'],indices,plan['chunk_size'])
        sweep.append(dict(eta=eta,validation=result,ce_change=result['ce']-base['ce']))
    configure_case_diffusion(model,baseline)
    return dict(records=records,baseline=base,single_layer_ablations=ablations,eta_sweep=sweep,
        scope='Untrained baseline hidden states; descriptive local-operator geometry and validation interventions. No causal claim of oversmoothing and no outcome-driven change to eta0.1 training arms.')


def preflight(root):
    prepare(root);plan=verify_source(root);identity=verify_identity(root)
    canonical=torch.load(root/'canonical-prefix.pt',map_location='cpu')
    captured=torch.load(root/'frozen-prefix.pt',map_location='cpu')
    assert len(canonical)==len(captured)
    assert all(torch.equal(a,b) for x,y in zip(canonical,captured) for a,b in zip(x,y))
    shutil.copyfile(root/'canonical-prefix.pt',root/'frozen-prefix.pt')
    assert sha256(root/'frozen-prefix.pt')==plan['canonical_prefix_file_sha256']
    identity['prefix_file_sha256']=sha256(root/'frozen-prefix.pt')
    identity['canonical_prefix']=True
    write(root/'identity.json',identity)
    baseline=next(c for c in plan['cases'] if c['method']=='frozen_swa')
    gpu_setup(baseline['seed']);model,_=load_case(root,baseline,plan,identity);model.eval()
    assert len(model.model.layers)==24
    data=datasets(plan,identity['manifest'])
    # Raw virtual scores must not change when only physical window size changes.
    z=model.model.embed_tokens(data['train'][2][None].cuda())
    a=model.model.layers[0].self_attn;raw=a.q_proj(model.model.layers[0].input_layernorm(z)).view(1,512,a.heads,a.head_dim).transpose(1,2)
    before=frozen_scores(a,raw)[0];old=a.window_size;a.window_size=247
    after=frozen_scores(a,raw)[0];a.window_size=old
    assert torch.equal(before,after)
    probe=json.loads((root/'probe.json').read_text());assert content_hash(probe)==plan['probe_content_sha256']
    diagnostic=diagnose(model,data,plan);write(root/'diagnostics.json',diagnostic)
    qualification=evaluate_probe(model,probe,near_only=True);write(root/'probe-qualification.json',qualification)
    assert prefix_digest(model)==identity['prefix_tensor_sha256']
    identity['weak_gate']=dict(passed=True,pinned_sink_coordinates=True,
        diagnostic_sha256=sha256(root/'diagnostics.json'),probe_qualification_sha256=sha256(root/'probe-qualification.json'),
        probe_qualified=qualification['qualified'])
    write(root/'identity.json',identity)
    print('WEAK_DIFFUSION_PREFLIGHT_PASSED','near_accuracy',qualification['near_accuracy'],
          'diagnostic_records',len(diagnostic['records']),flush=True)


def extra_evaluation(root,model,folder,plan,identity,case):
    probe=json.loads((root/'probe.json').read_text());assert content_hash(probe)==plan['probe_content_sha256']
    result=evaluate_probe(model,probe);write(folder/'retrieval.json',result)
    return dict(retrieval_sha256=sha256(folder/'retrieval.json'),probe_content_sha256=content_hash(probe),
                retrieval_qualified=result['qualified'],near_accuracy=result['near_accuracy'])


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','trial'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int,default=0)
    p.add_argument('--attempt',type=int,default=1);p.add_argument('--resume-from',type=Path)
    a=p.parse_args()
    if a.action=='prepare':preflight(a.root)
    else:trial(a.root,a.index,a.attempt,a.resume_from,
        post_training=lambda m,f,p,i,c:extra_evaluation(a.root,m,f,p,i,c))


if __name__=='__main__':main()
