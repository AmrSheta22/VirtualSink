"""Constrain the frozen pair objective to pairs containing candidate rank zero."""
import importlib.util
from pathlib import Path
import torch

from late_complement_router import standardize

POLICIES=('anchor_raw_late','max_raw_late','pair_raw_late',
          'anchor_cosine_late','max_cosine_late','pair_cosine_late')


def anchored_rank_pair(ids,relevance,link_scores,link_weight=1.):
    valid=ids>=0;c=ids.shape[-1]
    if c<2:return ids
    # Keep both standardization populations identical to the unrestricted score.
    rz=standardize(relevance,valid)
    backward=valid[..., :,None]&valid[...,None,:]&(ids[..., :,None]>ids[...,None,:])
    lz=standardize(link_scores.flatten(-2),backward.flatten(-2)).reshape_as(link_scores)
    score=rz[..., :,None]+rz[...,None,:]+link_weight*lz
    position=torch.arange(c,device=ids.device)
    contains_first=(position[:,None]==0)|(position[None,:]==0)
    allowed=backward&contains_first
    winner=score.masked_fill(~allowed,-torch.inf).flatten(-2).argmax(-1)
    a=torch.div(winner,c,rounding_mode='floor');b=winner%c
    locations=torch.stack((torch.minimum(a,b),torch.maximum(a,b)),-1)
    selected=torch.gather(ids,-1,locations)
    return torch.where(allowed.flatten(-2).any(-1,keepdim=True),selected,ids[...,:2])


def isolated_implementation(original):
    """Execute the byte-pinned parent file in a private module namespace.

    Only the argmax constraint changes. The original module and its controls
    remain untouched, including when several controllers coexist in tests.
    """
    path=Path(original.__file__)
    spec=importlib.util.spec_from_file_location('_isolated_anchored_pair',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.rank_pair=anchored_rank_pair
    return module


def make_controller(policy,graph,parent_module):
    if policy not in POLICIES:raise ValueError('unknown anchored study policy')
    anchored=policy.startswith('anchor_')
    mapped=policy.replace('anchor_','pair_',1) if anchored else policy
    implementation=isolated_implementation(parent_module) if anchored else parent_module
    inner=implementation.make_controller(mapped,graph)
    class Audited:
        def __getattr__(self,name):return getattr(inner,name)
        def __call__(self,q,k,cfg):
            out=inner(q,k,cfg);layer=len(inner.records)-1
            record=inner.records[-1];record['study_policy']=policy
            record['anchor_constraint_active']=anchored and layer>=16
            if 'candidates_by_kv_group' in record:
                pools=record['candidates_by_kv_group'];selected=record['selected_by_kv_group']
                retained=[z[0]==pool[0] for z,pool in zip(selected,pools)]
                record['rank1_retained_by_kv_group']=retained
                if anchored and not all(retained):raise ValueError('anchored reranker displaced rank1')
            return out
    return Audited()
