"""Training-only SWA attention totals -> one raw K/V slot per head."""
import torch


def weights_from_totals(totals):
    if totals.ndim!=3 or totals.shape[-1]!=4 or not torch.isfinite(totals).all() or (totals<0).any():raise ValueError('Expected finite nonnegative layer/head/four-token attention totals')
    denom=totals.double().sum(-1,keepdim=True)
    if (denom<=0).any():raise ValueError('Cannot normalize zero attention mass')
    return totals.double()/denom


def collapse(pairs,weights):
    if len(pairs)!=weights.shape[0]:raise ValueError('Layer count mismatch')
    result=[]
    for index,layer in enumerate(pairs):
        row={}
        for name in ['key','value']:
            tensor=layer[name]
            if tensor.ndim!=3 or tensor.shape[:2]!=weights[index].shape or not torch.isfinite(tensor).all():raise ValueError('Expected raw head/four-slot/dimension KV')
            row[name]=(tensor.double()*weights[index,:, :,None].to(tensor.device)).sum(1,keepdim=True).to(tensor.dtype)
        result.append(row)
    return result
