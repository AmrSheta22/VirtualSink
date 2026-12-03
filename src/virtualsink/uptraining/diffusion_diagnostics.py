"""Dense, small-block diagnostics only; never used by the training backend."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def transport_statistics(probabilities,values,window):
    """Conditional physical mass and value geometry at fixed baseline inputs.

    Retain all query heads. Statistics exclude the first W query positions when
    possible so missing early history does not dominate the averages. Dense P**2
    is intentional for this bounded diagnostic and is not a training tensor.
    """
    p=probabilities;length=p.shape[-1]
    if p.ndim!=4 or p.shape[-2]!=length or values.shape[:3]!=p.shape[:3]:
        raise ValueError('expected square (B,H,T,T) transport and (B,H,T,D) values')
    if not isinstance(window,int) or isinstance(window,bool) or window<1:raise ValueError('positive window required')
    two=p@p;one=p@values;deep=p@one
    rows=torch.arange(length,device=p.device)[:,None];cols=torch.arange(length,device=p.device)[None]
    remote=cols<rows-window+1
    start=window if window<length else 0
    remote_mass=(two*remote).sum(-1)[...,start:]
    a=one[:,:,start:];b=deep[:,:,start:]
    rms_a=a.square().mean((-1,-2)).sqrt();rms_b=b.square().mean((-1,-2)).sqrt()
    var_a=(a-a.mean(-2,keepdim=True)).square().mean((-1,-2))
    var_b=(b-b.mean(-2,keepdim=True)).square().mean((-1,-2))
    eps=1e-30
    result=dict(remote_mass_by_head=remote_mass.mean((0,2)).cpu().tolist(),
        rms_ratio_by_head=(rms_b/rms_a.clamp_min(eps)).mean(0).cpu().tolist(),
        centered_variance_ratio_by_head=(var_b/var_a.clamp_min(eps)).mean(0).cpu().tolist(),
        delta_rms_ratio_by_head=((b-a).square().mean((-1,-2)).sqrt()/rms_a.clamp_min(eps)).mean(0).cpu().tolist(),
        one_hop_centered_variance_by_head=var_a.mean(0).cpu().tolist(),
        two_hop_centered_variance_by_head=var_b.mean(0).cpu().tolist(),
        eligible_queries=length-start)
    if a.shape[-2]>1:
        result['one_hop_adjacent_cosine_by_head']=F.cosine_similarity(a[:,:,:-1],a[:,:,1:],dim=-1).mean((0,2)).cpu().tolist()
        result['two_hop_adjacent_cosine_by_head']=F.cosine_similarity(b[:,:,:-1],b[:,:,1:],dim=-1).mean((0,2)).cpu().tolist()
    return result
