"""Full-valued, per-KV-head Qwen prefix; no affine zero-value sink branch.

Saved total capacity includes four raw KV slots. Trim after prediction: one
transient real entry. Parallel training uses the same inclusive recent mask.
"""
import types
import torch
from .alternating_windows import rotate


def install(model,pairs,capacity=1024,arm='frozen'):
    if arm not in ['frozen','values','joint'] or capacity<=4 or len(pairs)!=len(model.model.layers):raise ValueError('Invalid fullKV configuration')
    for p in model.parameters():p.requires_grad_(False)
    for layer,(k,v) in zip(model.model.layers,pairs):
        a=layer.self_attn;expected=(1,a.kv_heads,4,a.head_dim)
        if k.shape!=expected or v.shape!=expected or not torch.isfinite(k).all() or not torch.isfinite(v).all():raise ValueError('Invalid per-KV-head prefix')
        a.virtual_keys=torch.nn.Parameter(k.detach().clone(),requires_grad=arm=='joint')
        a.virtual_values=torch.nn.Parameter(v.detach().clone(),requires_grad=arm in ['values','joint'])
        a.virtual_capacity=capacity;a.forward=types.MethodType(forward,a)
        a.sink_disabled=True
    return model


def attend(a,q,k,v,qi,ki):
    groups=a.heads//a.kv_heads;recent=a.virtual_capacity-4
    qr=rotate(q,qi+4,a.rope_theta);kr=rotate(k,ki+4,a.rope_theta).repeat_interleave(groups,1)
    real=(qr@kr.transpose(-1,-2))*a.head_dim**-.5
    allowed=(ki[None]<=qi[:,None]) & (qi[:,None]-ki[None]<=recent)
    real=real.masked_fill(~allowed,-torch.inf)
    qm=rotate(q,qi.clamp(max=recent)+4,a.rope_theta)
    km=rotate(a.virtual_keys,torch.arange(4,device=q.device),a.rope_theta).repeat_interleave(groups,1)
    memory=(qm@km.transpose(-1,-2))*a.head_dim**-.5
    weights=torch.cat((memory,real),-1).softmax(-1)
    values=torch.cat((a.virtual_values.expand(q.shape[0],-1,-1,-1),v),2).repeat_interleave(groups,1)
    return weights@values,weights[...,:4].sum(-1)


def forward(self,x):
    b,n,_=x.shape;q,k,v=[p(x).view(b,n,-1,self.head_dim).transpose(1,2) for p in [self.q_proj,self.k_proj,self.v_proj]]
    out=[];mass=[];recent=self.virtual_capacity-4
    for start in range(0,n,self.chunk_size):
        end=min(n,start+self.chunk_size);left=max(0,start-recent)
        z,u=attend(self,q[:,:,start:end],k[:,:,left:end],v[:,:,left:end],torch.arange(start,end,device=x.device),torch.arange(left,end,device=x.device))
        out.append(z);mass.append(u)
    return self.o_proj(torch.cat(out,2).transpose(1,2).reshape(b,n,-1)),torch.cat(mass,2)


class Decoder:
    def __init__(self,model,capacity=1024):
        self.model=model.eval();self.capacity=capacity;self.cache=[None]*len(model.model.layers);self.last_usage=None
        for l in model.model.layers:l.self_attn.virtual_capacity=capacity
    @torch.no_grad()
    def step(self,token):
        x=self.model.model.embed_tokens(token.reshape(1,1));usage=[]
        for i,l in enumerate(self.model.model.layers):
            a=l.self_attn;q,k,v=[p(l.input_layernorm(x)).view(1,1,-1,a.head_dim).transpose(1,2) for p in [a.q_proj,a.k_proj,a.v_proj]]
            if self.cache[i] is not None:k=torch.cat((self.cache[i][0],k),2);v=torch.cat((self.cache[i][1],v),2)
            ki=torch.arange(k.shape[2],device=x.device);z,u=attend(a,q,k,v,ki[-1:],ki)
            x=x+a.o_proj(z.transpose(1,2).reshape(1,1,-1));x=x+l.mlp(l.post_attention_layernorm(x))
            self.cache[i]=(k[:,:,-(self.capacity-4):],v[:,:,-(self.capacity-4):]);usage.append(u[0,:,0])
        self.last_usage=torch.stack(usage)
        return self.model.lm_head(self.model.model.norm(x))[0,0]


class DeltaReference:
    """Independent cached oracle: absolute-rotated keys, cache-index delta rotation.

    Does not call production attend/rotate, and never recomputes old hidden states.
    """
    def __init__(self,model,pairs,capacity=1024):
        self.model=model.eval();self.capacity=capacity;self.steps=0;self.cache=[]
        for l,(k,v) in zip(model.model.layers,pairs):
            pos=torch.arange(4,device=k.device);self.cache.append((self.rope(l.self_attn,k,pos),v.clone(),pos))
    @staticmethod
    def rope(a,t,pos):
        inv=a.rope_theta**(-torch.arange(0,a.head_dim,2,device=t.device).float()/a.head_dim)
        phase=torch.outer(pos.float(),inv).repeat(1,2)[None,None];left,right=t.chunk(2,-1)
        return t*phase.cos()+torch.cat((-right,left),-1)*phase.sin()
    @torch.no_grad()
    def step(self,token):
        x=self.model.model.embed_tokens(token.reshape(1,1))
        for i,l in enumerate(self.model.model.layers):
            a=l.self_attn;q,k,v=[p(l.input_layernorm(x)).reshape(1,1,-1,a.head_dim).transpose(1,2) for p in [a.q_proj,a.k_proj,a.v_proj]]
            pk,pv,pp=self.cache[i];absolute=torch.tensor([self.steps+4],device=x.device)
            k=torch.cat((pk,self.rope(a,k,absolute)),2);v=torch.cat((pv,v),2);pos=torch.cat((pp,absolute))
            index=torch.arange(len(pos),device=x.device);kr=self.rope(a,k,index-pos);qr=self.rope(a,q,index[-1:]);groups=a.heads//a.kv_heads
            weights=(qr@kr.repeat_interleave(groups,1).transpose(-1,-2)/a.head_dim**.5).softmax(-1)
            z=weights@v.repeat_interleave(groups,1);x=x+a.o_proj(z.transpose(1,2).reshape(1,1,-1));x=x+l.mlp(l.post_attention_layernorm(x))
            if len(pos)>self.capacity:
                select=torch.cat((torch.arange(4,device=x.device),torch.arange(len(pos)-(self.capacity-4),len(pos),device=x.device)))
                k=k.index_select(2,select);v=v.index_select(2,select);pos=pos.index_select(0,select)
            self.cache[i]=(k,v,pos)
        self.steps+=1
        return self.model.lm_head(self.model.model.norm(x))[0,0]
