"""Independent per-block semantic writer; frozen source features, differentiable slots."""
from dataclasses import replace
import torch
from torch import nn
from .block_memory import BlockMemoryLM

class FactWriter(nn.Module):
    def __init__(self,heads,width):
        super().__init__()
        self.query=nn.Parameter(torch.randn(heads,3,width)*width**-.5)
        eye=torch.eye(width).expand(heads,3,width,width).clone()
        self.key_matrix=nn.Parameter(eye.clone())
        self.value_matrix=nn.Parameter(eye.clone())

    def forward(self,keys,values,learned=True):
        b,h,t,d=keys.shape
        if learned:
            weights=torch.einsum('hrd,bhtd->bhrt',self.query,keys).mul(d**-.5).softmax(-1)
            k=torch.einsum('bhrt,bhtd->bhrd',weights,keys)
            v=torch.einsum('bhrt,bhtd->bhrd',weights,values)
            return (torch.einsum('bhrd,hrde->bhre',k,self.key_matrix),
                    torch.einsum('bhrd,hrde->bhre',v,self.value_matrix))
        return keys.mean(2,keepdim=True).expand(b,h,3,d),values.mean(2,keepdim=True).expand(b,h,3,d)

class SemanticMemoryLM(BlockMemoryLM):
    def __init__(self,base,capacity=128):
        super().__init__(base,capacity,capacity)
        self.writers=nn.ModuleList([FactWriter(l.self_attn.heads,l.self_attn.head_dim) for l in base.model.layers])
        self.writers.to(base.model.embed_tokens.weight.device)
        self.checkpointing=True

    def get_extra_state(self):
        return dict(architecture='semantic_block_writer_v1',capacity=self.capacity,slots=3)

    def _validate_state(self,state,batch,device):
        # External block slots have their own lifetime, independent of decoder position.
        clean=replace(state,layers=tuple(replace(s,memory_key=s.memory_key[:,:,:0],memory_value=s.memory_value[:,:,:0]) for s in state.layers))
        if state.position>self.capacity:raise ValueError('decoder exceeds isolated-query budget')
        super()._validate_state(clean,batch,device)
        slots=state.layers[0].memory_key.shape[2]
        if slots%3:raise ValueError('incomplete memory block')
        for layer,s in zip(self.base.model.layers,state.layers):
            shape=(batch,layer.self_attn.heads,slots,layer.self_attn.head_dim)
            if any(t.shape!=shape or t.dtype!=torch.float32 or t.device!=device for t in (s.memory_key,s.memory_value)):
                raise ValueError('invalid external memory')

    @torch.no_grad()
    def features(self,tokens):
        if tokens.shape[1]>self.capacity:raise ValueError('source must be chunked before writing')
        result=super().forward(tokens,read_memory=False,read_null=False)
        return tuple((s.key.repeat_interleave(l.self_attn.heads//l.self_attn.kv_heads,1),
                      s.value.repeat_interleave(l.self_attn.heads//l.self_attn.kv_heads,1))
                     for l,s in zip(self.base.model.layers,result.state.layers))

    def write(self,features,learned=True):
        return tuple(w(k,v,learned) for w,(k,v) in zip(self.writers,features))

    def query_state(self,blocks):
        if not blocks:raise ValueError('at least one written block required')
        state=self.initial_state(blocks[0][0][0].shape[0])
        return replace(state,layers=tuple(replace(s,memory_key=torch.cat([b[i][0] for b in blocks],2),
            memory_value=torch.cat([b[i][1] for b in blocks],2)) for i,s in enumerate(state.layers)))

    def configure_training(self,learned=True,joint=False):
        for p in self.parameters():p.requires_grad_(False)
        active=list(self.writers.parameters()) if learned else []
        for bank in self.memory:
            active.extend((bank.role_bias,bank.null_weight,bank.null_bias))
        for p in active:p.requires_grad_(True)
        groups=[dict(params=active,lr=3e-4,weight_decay=0.)]
        if joint:
            base=[p for n,p in self.base.named_parameters() if not n.endswith(('.sink_w','.sink_b','.sink_v'))]
            for p in base:p.requires_grad_(True)
            groups.append(dict(params=base,lr=1e-5,weight_decay=.01))
        return groups
