"""Distinct packed retained-prefix and separate fixed-bank ring layouts."""
import torch
from .prefix_kv import rotate
from .preallocated_prefix_kv import PreallocatedPrefixKVDecoder


def joint_split_attention(attention,q,pk,pv,rk,rv):
    """One softmax over both banks; never concatenate raw keys or values."""
    b,h,n,d=q.shape
    def scores(keys):
        width=keys.shape[2]
        empty=torch.empty((b*h,n,width),device=q.device,dtype=q.dtype)
        return torch.baddbmm(empty,q.reshape(b*h,n,d),keys.reshape(b*h,width,d).transpose(1,2),
                             beta=0,alpha=attention.norm_factor).view(b,h,n,width)
    logits=torch.cat((scores(pk),scores(rk)),-1)
    weights=logits.softmax(-1).to(rv.dtype)
    slots=pk.shape[2]
    return weights[...,:slots]@pv + weights[...,slots:]@rv


class PackedSplitAttentionDecoder(PreallocatedPrefixKVDecoder):
    """Packed layout control with the separate-bank attention arithmetic."""
    separate=False

    def all_cache_tensors(self):return [t for pair in self.cache for t in pair]

    def prefix_pairs(self):return [(k[:,:,:self.slots],v[:,:,:self.slots]) for k,v in self.cache]

    @torch.no_grad()
    def step(self,token):
        index=self.steps%self.ring_size
        length=min(self.steps+1,self.ring_size)
        positions=torch.arange(length,device=token.device)
        if self.steps>=self.ring_size:positions=(positions-(index+1))%self.ring_size
        prefix_positions=torch.arange(self.slots,device=token.device)
        query_position=torch.tensor([self.slots+length-1],device=token.device)
        x=self.model.gpt_neox.embed_in(token.reshape(1,1))
        for i,layer in enumerate(self.model.gpt_neox.layers):
            a=layer.attention
            q,k,v=a.query_key_value(layer.input_layernorm(x)).view(1,1,a.num_attention_heads,3*a.head_size).permute(0,2,1,3).chunk(3,-1)
            if self.separate:
                keys,values=self.cache[i];pk,pv=self.memory[i];offset=0
            else:
                keys,values=self.cache[i];pk,pv=keys[:,:,:self.slots],values[:,:,:self.slots];offset=self.slots
            keys[:,:,offset+index:offset+index+1].copy_(k)
            values[:,:,offset+index:offset+index+1].copy_(v)
            rk=rotate(a,keys[:,:,offset:offset+length],positions+self.slots)
            pk=rotate(a,pk,prefix_positions)
            qr=rotate(a,q,query_position)
            out=joint_split_attention(a,qr,pk,pv,rk,values[:,:,offset:offset+length])
            out=a.dense(out.transpose(1,2).reshape(1,1,-1))
            if self.model.config.use_parallel_residual:x=layer.mlp(layer.post_attention_layernorm(x))+out+x
            else:x=x+out;x=layer.mlp(layer.post_attention_layernorm(x))+x
        self.steps+=1
        return self.model.embed_out(self.model.gpt_neox.final_layer_norm(x))[0,0]


class SeparateVirtualKVDecoder(PackedSplitAttentionDecoder):
    """Four genuinely separate immutable KV slots + a recent-only ring."""
    separate=True

    def __init__(self,model,pairs,capacity=1024):
        self.model=model.eval();self.capacity=capacity;self.slots=pairs[0][0].shape[1]
        self.recent=capacity-self.slots
        if self.recent<=0:raise ValueError('Invalid capacity')
        self.ring_size=self.recent+1;self.steps=0;self.cache=[];self.memory=[]
        for key,value in pairs:
            prefix=(key[None].detach().clone(),value[None].detach().clone())
            shape=(1,key.shape[0],self.ring_size,key.shape[-1])
            recent=tuple(torch.empty(shape,device=key.device,dtype=key.dtype) for _ in range(2))
            self.memory.append(prefix);self.cache.append(recent)
            for p,r in zip(prefix,recent):assert p.storage().data_ptr()!=r.storage().data_ptr()

    def prefix_pairs(self):return self.memory

    def all_cache_tensors(self):
        return [t for banks in [self.memory,self.cache] for pair in banks for t in pair]

    def logical_saved_bytes(self):
        total=sum(t.numel()*t.element_size() for pair in self.memory for t in pair)
        return total+sum(t.shape[0]*t.shape[1]*min(self.steps,self.recent)*t.shape[-1]*t.element_size()
                         for pair in self.cache for t in pair)
