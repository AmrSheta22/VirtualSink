"""Evaluation-only NeoX prefix decoder using official combined attention math.

The frozen parallel training forward is untouched. Cache, raw KV, positions,
softmax domain and current-token/transient capacity are unchanged; _attn uses
the pretrained model's combined baddbmm/scaling/softmax/bmm operation order.
"""
import torch
from virtualsink.uptraining.prefix_kv import PrefixKVDecoder,rotate,attend


class ReferenceMathPrefixDecoder(PrefixKVDecoder):
    def __init__(self,model,capacity=1024,probe_positions=()):
        super().__init__(model,capacity)
        self.position=0;self.probe_positions=set(probe_positions);self.math_probes=[]

    @torch.no_grad()
    def step(self,token):
        x=self.model.gpt_neox.embed_in(token.reshape(1,1))
        for index,layer in enumerate(self.model.gpt_neox.layers):
            a=layer.attention;z=layer.input_layernorm(x)
            q,k,v=a.query_key_value(z).view(1,1,a.num_attention_heads,3*a.head_size).permute(0,2,1,3).chunk(3,-1)
            if self.cache[index] is not None:
                k=torch.cat((self.cache[index][0],k),2);v=torch.cat((self.cache[index][1],v),2)
            keys=torch.cat((a.virtual_keys[None],k),2)
            values=torch.cat((a.virtual_values[None],v),2)
            query=rotate(a,q,torch.tensor([keys.shape[2]-1],device=x.device))
            rotated=rotate(a,keys,torch.arange(keys.shape[2],device=x.device))
            output,weights=a._attn(query,rotated,values,attention_mask=None,head_mask=None)
            if self.position in self.probe_positions:
                positions=torch.arange(k.shape[2],device=x.device)
                legacy,_=attend(a,q,k,v,positions[-1:],positions)
                # Same q/k/v, mask, dtype and positions: only operation grouping differs.
                self.math_probes.append(dict(position=self.position,layer=index,
                    old_split_vs_official_max_error=float((legacy-output).abs().max()),
                    old_split_vs_official_relative_l2=float((legacy-output).norm()/output.norm().clamp_min(1e-30))))
            if getattr(a,'observe_virtual',False):a.last_virtual_weights=weights[...,:self.slots].detach()
            output=a.dense(output.transpose(1,2).reshape(1,1,-1))
            if self.model.config.use_parallel_residual:x=layer.mlp(layer.post_attention_layernorm(x))+output+x
            else:
                x=x+output;x=layer.mlp(layer.post_attention_layernorm(x))+x
            recent=self.capacity-self.slots
            self.cache[index]=(k[:,:,-recent:],v[:,:,-recent:])
        self.position+=1
        return self.model.embed_out(self.model.gpt_neox.final_layer_norm(x))[0,0]


def bind_modules():
    """Use one evaluation backend for oracle, learned/frozen and natural controls."""
    import run_kv_model_scale as extension
    import run_pythia_cache_intervention as common
    for module in [extension,extension.base,extension.factorial,extension.scale,extension.experiment,common]:
        module.PrefixKVDecoder=ReferenceMathPrefixDecoder
    return extension
