import copy
import math
import pytest
import torch
from virtualsink.uptraining.query_rerank import rerank_attention,discover_candidates,configure_rerank,configure_joint_rerank
from virtualsink.uptraining.frozen_prefix import install_frozen_prefix,prefix_digest
from virtualsink.uptraining.frozen_window_sinks import capture_prefix
from test_diffusion_frozen_prefix import model


def dense_reference(q,k,v,sink,sv,window,eta,bridges,parents):
    b,h,t,d=q.shape;positions=torch.arange(t)
    mask=(positions[None,:]<=positions[:,None])&(positions[None,:]>=positions[:,None]-window+1)
    score=(q@k.transpose(-1,-2)/math.sqrt(d)).masked_fill(~mask,-torch.inf)
    p=score.softmax(-1);joint=torch.cat((score,sink),-1).softmax(-1)
    gate=joint[...,:t].sum(-1);source=joint[...,t:]@sv
    out=[];sets={}
    for batch in range(b):
        heads=[]
        for head in range(h):
            rows=[]
            for i in range(t):
                js=sorted(range(max(0,i-window+1),i+1),key=lambda j:(-float(p[batch,head,i,j].detach()),-j))[:bridges]
                candidates=set()
                for j in js:
                    ls=sorted(range(max(0,j-window+1),max(0,i-window+1)),key=lambda l:(-float(p[batch,head,j,l].detach()),-l))[:parents]
                    candidates.update(ls)
                ids=sorted(candidates,reverse=True);sets[batch,head,i]=ids
                local=p[batch,head,i]@v[batch,head]
                if ids:
                    remote=(q[batch,head,i]@k[batch,head,ids].T/math.sqrt(d)).softmax(-1)@v[batch,head,ids]
                else:remote=local
                rows.append(gate[batch,head,i]*((1-eta)*local+eta*remote)+source[batch,head,i])
            heads.append(torch.stack(rows))
        out.append(torch.stack(heads))
    return torch.stack(out),gate,sets


@pytest.mark.parametrize('window',[1,3,12])
def test_values_candidates_and_gradients_against_independent_dense_reference(window):
    torch.manual_seed(71)
    q,k,v=[torch.randn(2,2,9,4,dtype=torch.float64,requires_grad=True) for _ in range(3)]
    sink=torch.randn(2,2,9,4,dtype=torch.float64,requires_grad=True)
    sv=torch.randn(2,4,4,dtype=torch.float64,requires_grad=True)
    observed={}
    def observe(pos,c,w,g):
        assert torch.isfinite(w).all()
        for batch in range(2):
            for head in range(2):
                for ii,i in enumerate(pos.tolist()):
                    observed[batch,head,i]=c[batch,head,ii][c[batch,head,ii]>=0].tolist()
    actual,ag=rerank_attention(q,k,v,sink,sv,window,2,.3,2,2,observe)
    expected,eg,sets=dense_reference(q,k,v,sink,sv,window,.3,2,2)
    assert observed==sets
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-12)
    torch.testing.assert_close(ag,eg,atol=1e-12,rtol=1e-12)
    args=(q,k,v,sink,sv)
    ga=torch.autograd.grad(actual.square().sum()+ag.sum(),args,retain_graph=True)
    ge=torch.autograd.grad(expected.square().sum()+eg.sum(),args)
    for a,e in zip(ga,ge):torch.testing.assert_close(a,e,atol=1e-11,rtol=1e-10)


def test_native_zero_eta_is_bitwise_ordinary_and_adds_no_parameters():
    m=model();pairs=capture_prefix(m,torch.tensor([2,3,5,7]));install_frozen_prefix(m,pairs,11)
    ids=torch.randint(0,31,(1,29));params=list(m.state_dict());before=prefix_digest(m)
    expected=m.model(ids).last_hidden_state
    configure_rerank(m,eta=0.)
    assert torch.equal(m.model(ids).last_hidden_state,expected)
    configure_rerank(m,eta=.1,bridges=2,parents=2)
    assert list(m.state_dict())==params and prefix_digest(m)==before
    actual=m.model(ids).last_hidden_state
    changed=ids.clone();changed[:,20:]=(changed[:,20:]+1)%31
    torch.testing.assert_close(m.model(changed).last_hidden_state[:,:20],actual[:,:20],atol=0,rtol=0)
    assert prefix_digest(m)==before


def test_dedup_ties_remote_boundary_and_oracle_only_final_within_support():
    q=k=torch.zeros(1,1,9,4,dtype=torch.float64)
    v=torch.randn_like(q);sink=torch.zeros(1,1,9,4,dtype=torch.float64);sv=torch.randn(1,4,4,dtype=torch.float64)
    observed=[]
    rerank_attention(q,k,v,sink,sv,3,2,.1,1,2,lambda p,c,w,g:observed.append((p,c)),oracle_span=(4,6))
    combined=torch.cat([c for _,c in observed],-2)
    # Top bridge is self on ties: normal candidate set is empty.
    assert (combined[:,:,:-1]==-1).all()
    assert set(combined[0,0,-1].tolist())=={4,5}
    observed=[]
    rerank_attention(q,k,v,sink,sv,3,3,.1,1,2,lambda p,c,w,g:observed.append(c),oracle_span=(0,2))
    assert (torch.cat(observed,-2)==-1).all()


@pytest.mark.parametrize('kwargs',[{'eta':float('nan')},{'bridges':0},{'parents':True}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):configure_rerank(model(),**kwargs)


def test_fresh_probe_counterfactuals_and_oracle_span():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
    from query_rerank_probe import build_probe,validate_probe
    vocabulary={}
    def encode(text):
        words=[text] if text.startswith(' ') and text.strip() in ['red','blue','green','yellow','black','white','orange','pink','unknown'] else text.split()
        return [vocabulary.setdefault(w,len(vocabulary)+1) for w in words]
    probe=build_probe(encode)
    assert validate_probe(probe) and len(probe['groups'])==16
    assert {g['seed'] for g in probe['groups']}=={607,809,1009,1201}
    assert all(g['fact_end']-g['fact_start']<=32 for g in probe['groups'])


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_values_and_selection_match_cpu():
    torch.manual_seed(19)
    q,k,v=[torch.randn(1,2,19,4) for _ in range(3)]
    sink=torch.randn(1,2,19,4);sv=torch.randn(2,4,4)
    cpu=rerank_attention(q,k,v,sink,sv,5,3,.1,3,2)
    gpu=rerank_attention(*[x.cuda() for x in (q,k,v,sink,sv)],5,3,.1,3,2)
    for a,b in zip(cpu,gpu):torch.testing.assert_close(a,b.cpu(),atol=1e-6,rtol=1e-5)


@pytest.mark.parametrize('mode',['paths','full'])
@pytest.mark.parametrize('window',[1,3,12])
def test_joint_normalizer_outputs_and_gradients_match_direct_dense_softmax(mode,window):
    torch.manual_seed(93)
    q,k,v=[torch.randn(2,2,9,4,dtype=torch.float64,requires_grad=True) for _ in range(3)]
    sink=torch.randn(2,2,9,4,dtype=torch.float64,requires_grad=True)
    sv=torch.randn(2,4,4,dtype=torch.float64,requires_grad=True)
    args=(q,k,v,sink,sv)
    actual,gate=rerank_attention(*args,window,2,None,2,2,normalization='joint',candidate_mode=mode)
    pos=torch.arange(9)
    mask=((pos[None,:]<=pos[:,None])&(pos[None,:]>=pos[:,None]-window+1))[None,None].expand(2,2,-1,-1).clone()
    if mode=='full':
        mask=((pos[None,:]<=pos[:,None])&(pos[None,:]>=pos[:,None]-2*(window-1)))[None,None].expand(2,2,-1,-1)
    else:
        _,_,sets=dense_reference(q,k,v,sink,sv,window,.1,2,2)
        for (b,h,i),ids in sets.items():mask[b,h,i,ids]=True
    scores=(q@k.transpose(-1,-2)/2).masked_fill(~mask,-torch.inf)
    joint=torch.cat((scores,sink),-1).softmax(-1)
    expected=joint[...,:9]@v+joint[...,9:]@sv
    eg=joint[...,:9].sum(-1)
    torch.testing.assert_close(actual,expected,atol=2e-12,rtol=2e-12)
    torch.testing.assert_close(gate,eg,atol=2e-12,rtol=2e-12)
    ga=torch.autograd.grad(actual.square().sum()+gate.sum(),args,retain_graph=True)
    ge=torch.autograd.grad(expected.square().sum()+eg.sum(),args)
    for a,e in zip(ga,ge):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a,e,atol=2e-11,rtol=2e-10)


def test_joint_remote_mass_can_exceed_old_fixed_cap_without_duplicate_sink():
    q=torch.zeros(1,1,5,2,dtype=torch.float64);q[0,0,4,0]=10
    k=torch.zeros_like(q);k[0,0,2,0]=10
    v=torch.zeros_like(q);v[0,0,2,0]=1
    sink=torch.zeros(1,1,5,4,dtype=torch.float64);sv=torch.zeros(1,4,2,dtype=torch.float64)
    legacy,_=rerank_attention(q,k,v,sink,sv,2,2,.1,1,1,oracle_span=(2,3))
    joint,g=rerank_attention(q,k,v,sink,sv,2,2,None,1,1,oracle_span=(2,3),normalization='joint')
    assert legacy[0,0,4,0]<.1 and joint[0,0,4,0]>.999 and g[0,0,4]>.999


def test_native_full_candidates_match_wide_and_project_once():
    m=model();pairs=capture_prefix(m,torch.tensor([2,3,5,7]));install_frozen_prefix(m,pairs,11,position_capacity=11)
    wide=copy.deepcopy(m)
    for layer in wide.model.layers:layer.self_attn.window_size=13
    before=prefix_digest(m);names=list(m.state_dict());counts={};hooks=[]
    for name,module in m.named_modules():
        if name.endswith(('q_proj','k_proj','v_proj','o_proj')):
            counts[name]=0
            def hook(module,inputs,output,n=name):counts[n]+=1
            hooks.append(module.register_forward_hook(hook))
    configure_joint_rerank(m,candidate_mode='full')
    ids=torch.randint(0,31,(1,29))
    actual=m.model(ids).last_hidden_state;expected=wide.model(ids).last_hidden_state
    assert all(c==1 for c in counts.values()) and list(m.state_dict())==names
    for hook in hooks:hook.remove()
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=2e-5)
    changed=ids.clone();changed[:,20:]=(changed[:,20:]+1)%31
    torch.testing.assert_close(m.model(changed).last_hidden_state[:,:20],actual[:,:20],atol=0,rtol=0)
    assert prefix_digest(m)==before


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_joint_cuda_matches_direct_cpu_reference():
    torch.manual_seed(901)
    q,k,v=[torch.randn(1,2,19,4) for _ in range(3)]
    sink=torch.randn(1,2,19,4);sv=torch.randn(2,4,4)
    cpu=rerank_attention(q,k,v,sink,sv,5,3,None,3,2,normalization='joint')
    gpu=rerank_attention(*[x.cuda() for x in (q,k,v,sink,sv)],5,3,None,3,2,normalization='joint')
    for a,b in zip(cpu,gpu):torch.testing.assert_close(a,b.cpu(),atol=1e-6,rtol=1e-5)
