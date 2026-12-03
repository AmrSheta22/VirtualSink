"""Read-only scoring probe: mean keys versus maximum token match per block."""
import math
import torch

METHODS=('mean_raw','max_raw','mean_cosine','max_cosine')
CUTOFFS=(1,2,4,8,16)


def block_max(scores,block_size):
    n=scores.shape[-1];pad=(-n)%block_size
    padded=torch.nn.functional.pad(scores,(0,pad),value=-torch.inf)
    value,offset=padded.reshape(*scores.shape[:-1],-1,block_size).max(-1)
    position=torch.arange(value.shape[-1],device=scores.device)*block_size+offset
    return value,position


def candidate_scores(query,mean_keys,token_keys,row,config):
    """Return B,G,M scores using one identical grouped query for every method.

    This function has no evidence metadata. Both token-based methods retain
    only completed remote blocks, exactly as the original semantic router.
    """
    if query.ndim!=4 or query.shape!=mean_keys.shape or token_keys.ndim!=4:
        raise ValueError('expected matching B,G,M,D landmarks and B,G,N,D token keys')
    if query.shape[:2]!=token_keys.shape[:2] or query.shape[-1]!=token_keys.shape[-1]:
        raise ValueError('query/key group dimensions disagree')
    if math.ceil(token_keys.shape[-2]/config.block_size)!=query.shape[-2]:
        raise ValueError('token/block counts disagree')
    if not 0<=row<query.shape[-2]:raise ValueError('query row outside sequence')
    dtype=torch.float64 if query.dtype==torch.float64 else torch.float32
    q=query[...,row:row+1,:].to(dtype);mean=mean_keys.to(dtype);tokens=token_keys.to(dtype)
    mean_raw=(q@mean.transpose(-1,-2)).squeeze(-2)/math.sqrt(q.shape[-1])/config.temperature
    raw_tokens=(q@tokens.transpose(-1,-2)).squeeze(-2)/math.sqrt(q.shape[-1])/config.temperature
    max_raw,raw_positions=block_max(raw_tokens,config.block_size)
    unit_q=torch.nn.functional.normalize(q,dim=-1)
    mean_cosine=(unit_q@torch.nn.functional.normalize(mean,dim=-1).transpose(-1,-2)).squeeze(-2)
    cosine_tokens=(unit_q@torch.nn.functional.normalize(tokens,dim=-1).transpose(-1,-2)).squeeze(-2)
    max_cosine,cos_positions=block_max(cosine_tokens,config.block_size)
    gap=math.ceil((config.window-1)/config.block_size)
    eligible=torch.arange(query.shape[-2],device=q.device)<row-gap
    scores={name:value.masked_fill(~eligible,-torch.inf) for name,value in
        zip(METHODS,[mean_raw,max_raw,mean_cosine,max_cosine])}
    return scores,dict(max_raw=raw_positions,max_cosine=cos_positions),mean.norm(dim=-1),eligible


def rank_bounds(values,target):
    score=values[target]
    if not math.isfinite(score):raise ValueError('evidence is not an eligible finite candidate')
    return 1+sum(x>score for x in values),sum(x>=score for x in values)


def describe_scores(scores,positions,norms,eligible,evidence,label_position):
    if next(iter(scores.values())).shape[0]!=1:raise ValueError('one sequence per probe required')
    # Transfer once per layer. All scorer metadata is consulted after ranking.
    arrays=torch.stack([scores[m] for m in METHODS]).detach().cpu().tolist()
    winners={m:p[0].detach().cpu().tolist() for m,p in positions.items()}
    norms=norms[0].detach().cpu().tolist();mask=eligible.detach().cpu().tolist()
    records={}
    for method,heads in zip(METHODS,arrays):
        heads=heads[0];records[method]=[]
        for head,values in enumerate(heads):
            order=sorted((i for i,allowed in enumerate(mask) if allowed),key=lambda j:(-values[j],j))
            if not order:raise ValueError('probe requires eligible remote blocks')
            facts={}
            for span in evidence:
                block=span['block'];best,worst=rank_bounds(values,block)
                fact=dict(block=block,rank_min=best,rank_max=worst,score=values[block],
                          mean_key_norm=norms[head][block])
                if method in winners:
                    pos=winners[method][head][block]
                    fact.update(winning_token_position=pos,winner_within_fact=span['start']<=pos<span['end'],
                                winner_is_counterfactual_label=pos==label_position)
                facts[span['kind']]=fact
            blocks={s['block'] for s in evidence};top=order[:16]
            norm_rank=sum(norms[head][j]<=norms[head][order[0]] for j in order)/len(order)
            records[method].append(dict(top_blocks=top,top_scores=[values[j] for j in top],facts=facts,
                top1_is_fact=order[0] in blocks,top1_mean_key_norm=norms[head][order[0]],
                top1_key_norm_percentile=norm_rank,
                fact_recall_at={str(k):len(set(order[:k])&blocks)/len(blocks) for k in CUTOFFS},
                both_at={str(k):blocks<=set(order[:k]) for k in CUTOFFS},
                eligible_blocks=len(order)))
    return records


def make_probe(graph):
    from ppr_distance_router import RouteIntervention
    class Probe(RouteIntervention):
        def __init__(self):
            super().__init__('semantic',graph);self.token_keys=None;self.key_layer=None;self.ranking=[]
        def begin(self,group):
            super().begin(group);self.token_keys=None;self.key_layer=None;self.ranking=[]
        def set_keys(self,index,keys):
            if index!=len(self.records):raise ValueError('key hook/layer order mismatch')
            self.token_keys=keys;self.key_layer=index
        def __call__(self,q,k,cfg):
            layer=len(self.records)
            if self.token_keys is None or self.key_layer!=layer:raise ValueError('missing current-layer keys')
            out=super().__call__(q,k,cfg);row=self.group['query_block']
            scores,positions,norms,eligible=candidate_scores(q,k,self.token_keys,row,cfg)
            # Original topk is checked independently of the stable diagnostic tie rule.
            chosen=scores['mean_raw'].topk(2,-1).indices
            if not torch.equal(chosen,out[0][...,row,:]):raise ValueError('raw mean scores do not reproduce semantic top2')
            self.ranking.append(dict(layer=layer,methods=describe_scores(scores,positions,norms,eligible,
                self.group['evidence'],self.group['label_position'])))
            return out
    return Probe()


def install_key_capture(model,probe):
    handles=[]
    for index,layer in enumerate(model.model.layers):
        attention=layer.self_attn
        def capture(module,args,output,attention=attention,index=index):
            b,n,_=output.shape
            probe.set_keys(index,output.view(b,n,attention.kv_heads,attention.head_dim).transpose(1,2))
        handles.append(attention.k_proj.register_forward_hook(capture))
    return handles
