"""Frozen prefix + recent raw KV ring; one transient entry, no KV concatenation.

Physical and virtual prefixes deliberately share this backend: four immutable
slots can be views of a preallocated bank in either interpretation. This avoids
giving only one method a better cache implementation.
"""
import torch
from .prefix_kv import rotate


class PreallocatedPrefixKVDecoder:
    def __init__(self, model, pairs, capacity=1024):
        self.model = model.eval()
        self.capacity = capacity
        self.slots = pairs[0][0].shape[1]
        self.recent = capacity-self.slots
        if self.recent <= 0: raise ValueError('Invalid capacity')
        self.ring_size = self.recent+1
        self.steps = 0
        self.cache = []
        for key,value in pairs:
            shape = (1,key.shape[0],capacity+1,key.shape[-1])
            bank = tuple(torch.empty(shape,device=key.device,dtype=key.dtype) for _ in range(2))
            bank[0][:,:,:self.slots].copy_(key[None])
            bank[1][:,:,:self.slots].copy_(value[None])
            self.cache.append(bank)

    @torch.no_grad()
    def step(self, token):
        index = self.steps % self.ring_size
        length = min(self.steps+1,self.ring_size)
        device = token.device
        physical = torch.arange(length,device=device)
        if self.steps >= self.ring_size:
            # Storage order differs from chronology after wrap; RoPE positions
            # track chronology. Attention reduction is permutation invariant in
            # exact arithmetic; actual numerical parity is gated separately.
            physical = (physical-(index+1)) % self.ring_size
        positions = torch.cat((torch.arange(self.slots,device=device),physical+self.slots))
        query_position = torch.tensor([self.slots+length-1],device=device)
        x = self.model.gpt_neox.embed_in(token.reshape(1,1))
        for layer,(keys,values) in zip(self.model.gpt_neox.layers,self.cache):
            a=layer.attention
            q,k,v=a.query_key_value(layer.input_layernorm(x)).view(1,1,a.num_attention_heads,3*a.head_size).permute(0,2,1,3).chunk(3,-1)
            keys[:,:,self.slots+index:self.slots+index+1].copy_(k)
            values[:,:,self.slots+index:self.slots+index+1].copy_(v)
            kr=rotate(a,keys[:,:,:self.slots+length],positions)
            qr=rotate(a,q,query_position)
            out,_=a._attn(qr,kr,values[:,:,:self.slots+length],attention_mask=None,head_mask=None)
            out=a.dense(out.transpose(1,2).reshape(1,1,-1))
            if self.model.config.use_parallel_residual:
                x=layer.mlp(layer.post_attention_layernorm(x))+out+x
            else:
                x=x+out;x=layer.mlp(layer.post_attention_layernorm(x))+x
        self.steps+=1
        return self.model.embed_out(self.model.gpt_neox.final_layer_norm(x))[0,0]

    def logical_saved_bytes(self):
        # One stale entry remains physically resident after eviction, ready to
        # overwrite. It is excluded from the saved logical capacity.
        entries=self.slots+min(self.steps,self.recent)
        return sum(t.shape[0]*t.shape[1]*entries*t.shape[-1]*t.element_size()
                   for pair in self.cache for t in pair)
