"""Independent block-selection and matched-attention-budget contracts."""
import math
import pytest
import torch
from virtualsink.uptraining.query_rerank import rerank_attention,discover_block_candidates,attention_matmul_budget


def manual_blocks(p,window,bridges,width):
    b,h,t,_=p.shape;result=torch.full((b,h,t,width),-1,dtype=torch.long)
    for batch in range(b):
        for i in range(t):
            available=min(max(0,i-window+1),window-1)
            if not available:continue
            left=max(0,i-2*(window-1));scores=[];starts=[]
            for block in range((available+width-1)//width):
                start=left+min(block*width,max(0,available-width));starts.append(start);mass=0.
                for head in range(h):
                    js=sorted(range(max(0,i-window+1),i+1),key=lambda j:(-float(p[batch,head,i,j]),-j))[:bridges]
                    for j in js:
                        for l in range(max(left,start,j-window+1),min(i-window,start+width-1,j)+1):
                            mass+=float(p[batch,head,i,j])*float(p[batch,head,j,l])/h
                scores.append(mass)
            chosen=max(range(len(scores)),key=lambda k:scores[k]);start=starts[chosen]
            ids=[j if j<=i-window else -1 for j in range(start,start+width)]
            result[batch,:,i]=torch.tensor(ids)
    return result


def test_block_routing_and_joint_gradients_match_independent_python_reference():
    torch.manual_seed(3201);b,h,t,d=2,2,17,4;window=7;width=4
    q,k,v=[torch.randn(b,h,t,d,dtype=torch.float64,requires_grad=True) for _ in range(3)]
    sink=torch.randn(b,h,t,4,dtype=torch.float64,requires_grad=True);sv=torch.randn(h,4,d,dtype=torch.float64,requires_grad=True)
    pos=torch.arange(t);mask=(pos[None,:]<=pos[:,None])&(pos[None,:]>=pos[:,None]-window+1)
    scores=(q@k.transpose(-1,-2)/math.sqrt(d)).masked_fill(~mask,-torch.inf);p=scores.softmax(-1)
    offset=torch.arange(window);indices=pos[:,None]-offset
    band=p.gather(-1,indices.clamp(min=0)[None,None].expand(b,h,-1,-1)).masked_fill((indices<0)[None,None],0)
    expected_candidates=manual_blocks(p.detach(),window,2,width)
    actual_candidates=discover_block_candidates(band.detach(),pos,window,2,width)
    assert torch.equal(actual_candidates,expected_candidates)
    selected=mask[None,None].expand(b,h,-1,-1).clone()
    for bb in range(b):
        for hh in range(h):
            for i in range(t):
                ids=expected_candidates[bb,hh,i];selected[bb,hh,i,ids[ids>=0]]=True
    logits=(q@k.transpose(-1,-2)/math.sqrt(d)).masked_fill(~selected,-torch.inf)
    joint=torch.cat((logits,sink),-1).softmax(-1)
    expected=joint[...,:t]@v+joint[...,t:]@sv;eg=joint[...,:t].sum(-1)
    actual,gate=rerank_attention(q,k,v,sink,sv,window,3,None,2,2,normalization='joint',candidate_mode='block')
    torch.testing.assert_close(actual,expected,atol=2e-12,rtol=2e-12)
    torch.testing.assert_close(gate,eg,atol=2e-12,rtol=2e-12)
    args=(q,k,v,sink,sv)
    ga=torch.autograd.grad(actual.square().sum()+gate.sum(),args,retain_graph=True)
    ge=torch.autograd.grad(expected.square().sum()+eg.sum(),args)
    for a,e in zip(ga,ge):torch.testing.assert_close(a,e,atol=2e-11,rtol=2e-10)


def test_adjacent_control_is_exact_wider_swa_and_same_issued_matmul_shapes():
    torch.manual_seed(3301);t=23;window=7;width=4
    q,k,v=[torch.randn(1,2,t,4,dtype=torch.float64) for _ in range(3)]
    sink=torch.randn(1,2,t,4,dtype=torch.float64);sv=torch.randn(2,4,4,dtype=torch.float64)
    counts=[];profiles=[]
    for mode in ['adjacent','block']:
        records=[]
        with torch.autograd.profiler.profile(record_shapes=True) as prof:
            out,gate=rerank_attention(q,k,v,sink,sv,window,3,None,2,2,
                observer=lambda p,c,w,g:records.append(c),normalization='joint',candidate_mode=mode)
        profiles.append([e.input_shapes for e in prof.function_events if e.name=='aten::bmm'])
        counts.append((torch.cat(records,-2)>=0).sum(-1))
        if mode=='adjacent':
            pos=torch.arange(t);mask=(pos[None,:]<=pos[:,None])&(pos[None,:]>=pos[:,None]-(window+width)+1)
            joint=torch.cat(((q@k.transpose(-1,-2)/2).masked_fill(~mask,-torch.inf),sink),-1).softmax(-1)
            torch.testing.assert_close(out,joint[...,:t]@v+joint[...,t:]@sv,atol=2e-12,rtol=2e-12)
            torch.testing.assert_close(gate,joint[...,:t].sum(-1),atol=2e-12,rtol=2e-12)
    assert profiles[0]==profiles[1] and torch.equal(counts[0],counts[1])
    budget=attention_matmul_budget(t,window,3,width)
    assert budget['valid_physical_edges']==sum(min(window+width,i+1) for i in range(t))
    assert budget['remote_slots_issued']==t*width


def test_block_ties_shared_heads_empty_prefix_and_future_independence():
    t=29;w=9;offset=torch.arange(w);pos=torch.arange(t);valid=pos[:,None]-offset>=0
    band=valid.to(torch.float64)[None,None].expand(1,3,-1,-1)
    band=band/band.sum(-1,keepdim=True)
    actual=discover_block_candidates(band,pos,w,3,4)
    assert (actual[:,:,:w]==-1).all() and torch.equal(actual[:,0],actual[:,1])
    later=band.clone();later[:,:,20:]=torch.flip(later[:,:,20:],[-1])
    changed=discover_block_candidates(later,pos,w,3,4)
    assert torch.equal(actual[:,:,:20],changed[:,:,:20])


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_block_cuda_matches_cpu():
    torch.manual_seed(3501)
    q,k,v=[torch.randn(1,2,29,4) for _ in range(3)]
    sink=torch.randn(1,2,29,4);sv=torch.randn(2,4,4)
    cpu=rerank_attention(q,k,v,sink,sv,9,3,None,2,2,normalization='joint',candidate_mode='block')
    gpu=rerank_attention(*[x.cuda() for x in (q,k,v,sink,sv)],9,3,None,2,2,normalization='joint',candidate_mode='block')
    for a,b in zip(cpu,gpu):torch.testing.assert_close(a,b.cpu(),atol=1e-6,rtol=1e-5)
