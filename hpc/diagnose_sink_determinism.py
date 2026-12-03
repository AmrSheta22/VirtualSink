"""Bug-focused diagnostics: poison, repeated outputs, and chronological controls.

Diagnostic-only chronological gathers are not part of a performance benchmark.
Never modifies historical decoders or relaxes recorded numerical tolerances.
"""
import argparse,hashlib,json,math,os,time
from pathlib import Path
import numpy as np
import torch
from benchmark_sink_fragmentation import write,metadata
from virtualsink.uptraining.prefix_kv import capture,rotate
from virtualsink.uptraining.preallocated_prefix_kv import PreallocatedPrefixKVDecoder
from virtualsink.uptraining.distinct_preallocated_kv import SeparateVirtualKVDecoder,joint_split_attention


class ChronologicalDecoder(PreallocatedPrefixKVDecoder):
    """Same circular storage, gather only for validation in original order."""
    def __init__(self,model,pairs,capacity=1024,split=False):
        super().__init__(model,pairs,capacity);self.split=split;self.reduction_samples=[]

    @torch.no_grad()
    def step(self,token):
        index=self.steps%self.ring_size;length=min(self.steps+1,self.ring_size)
        order=torch.arange(length,device=token.device)
        if self.steps>=self.ring_size:order=(order+index+1)%self.ring_size
        positions=torch.arange(self.slots+length,device=token.device)
        query_position=positions[-1:]
        x=self.model.gpt_neox.embed_in(token.reshape(1,1))
        for layer_index,(layer,(keys,values)) in enumerate(zip(self.model.gpt_neox.layers,self.cache)):
            a=layer.attention
            q,k,v=a.query_key_value(layer.input_layernorm(x)).view(1,1,a.num_attention_heads,3*a.head_size).permute(0,2,1,3).chunk(3,-1)
            keys[:,:,self.slots+index:self.slots+index+1].copy_(k)
            values[:,:,self.slots+index:self.slots+index+1].copy_(v)
            rk=keys[:,:,self.slots:self.slots+length].index_select(2,order)
            rv=values[:,:,self.slots:self.slots+length].index_select(2,order)
            fullk=torch.cat((keys[:,:,:self.slots],rk),2);fullv=torch.cat((values[:,:,:self.slots],rv),2)
            kr=rotate(a,fullk,positions);qr=rotate(a,q,query_position)
            native,_=a._attn(qr,kr,fullv,attention_mask=None,head_mask=None)
            split=joint_split_attention(a,qr,kr[:,:,:self.slots],fullv[:,:,:self.slots],kr[:,:,self.slots:],fullv[:,:,self.slots:])
            if not self.split and layer_index in [0,len(self.cache)-1] and self.steps in [0,self.recent-1,self.recent,self.ring_size,self.ring_size+1,2*self.ring_size]:
                # Gold reference for attention arithmetic on the SAME FP32
                # rotated tensors, not a claim about a full FP64 model.
                gold=((qr.double()@kr.double().transpose(-1,-2))*a.norm_factor).softmax(-1)@fullv.double()
                self.reduction_samples.append({'prediction':self.steps+1,'layer':layer_index,
                    'native_vs_fp64_max':float((native.double()-gold).abs().max()),
                    'split_vs_fp64_max':float((split.double()-gold).abs().max()),
                    'split_vs_native_max':float((split-native).abs().max())})
            out=split if self.split else native
            out=a.dense(out.transpose(1,2).reshape(1,1,-1))
            if self.model.config.use_parallel_residual:x=layer.mlp(layer.post_attention_layernorm(x))+out+x
            else:x=x+out;x=layer.mlp(layer.post_attention_layernorm(x))+x
        self.steps+=1
        return self.model.embed_out(self.model.gpt_neox.final_layer_norm(x))[0,0]


def poison(decoder):
    with torch.no_grad():
        offset=0 if isinstance(decoder,SeparateVirtualKVDecoder) else decoder.slots
        for k,v in decoder.cache:
            k[:,:,offset:].fill_(float('nan'));v[:,:,offset:].fill_(float('nan'))


def evidence(values,expected,target):
    diff=(values-expected).abs()
    return {'max_logit_error':float(diff.max()),'relative_l2':float((values-expected).norm()/expected.norm()),
            'strict_violation_elements':int((diff>(.003+.0001*expected.abs())).sum()),
            'target_ce_error':abs(float(torch.nn.functional.cross_entropy(values[None],target))-float(torch.nn.functional.cross_entropy(expected[None],target)))}


@torch.no_grad()
def run(root,capacity=1024):
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(1729);np.random.seed(1729);torch.set_num_threads(4)
    from run_prefix_kv import load,ASSETS
    from streaming_llm.pos_shift.modify_gpt_neox import enable_gpt_neox_pos_shift_attention
    from streaming_llm.kv_cache import StartRecentKVCache
    n=2*(capacity-3)+17
    with np.load(ASSETS/'data/pythia28-test.npz') as f:tokens=f['book000'][:n+5].astype('<i8',copy=True)
    ids=torch.tensor(tokens,device='cuda');model=load();pairs=capture(model,ids[:4]);teacher=load()
    for m in [model,teacher]:
        for p in m.parameters():p.requires_grad_(False)
    enable_gpt_neox_pos_shift_attention(teacher)
    past=tuple((k[None].clone(),v[None].clone()) for k,v in pairs);cache=StartRecentKVCache(4,capacity-4)
    decoders={'ring_native':PreallocatedPrefixKVDecoder(model,pairs,capacity),
              'ring_native_poison':PreallocatedPrefixKVDecoder(model,pairs,capacity),
              'ring_separate':SeparateVirtualKVDecoder(model,pairs,capacity),
              'ring_separate_poison':SeparateVirtualKVDecoder(model,pairs,capacity),
              'chronological_native':ChronologicalDecoder(model,pairs,capacity,False),
              'chronological_native_poison':ChronologicalDecoder(model,pairs,capacity,False),
              'chronological_split':ChronologicalDecoder(model,pairs,capacity,True),
              'chronological_split_poison':ChronologicalDecoder(model,pairs,capacity,True)}
    for name,d in decoders.items():
        if name.endswith('_poison'):poison(d)
    summaries={name:{'max_logit_error':0.,'max_relative_l2':0.,'max_target_ce_error':0.,'strict_violation_elements':0,'first_violation':None,
                     'before_ring_wrap_max_logit':0.,'after_ring_wrap_max_logit':0.} for name in decoders}
    repeated={name:{'unequal_vectors':0,'max_abs_difference':0.} for name in decoders if not name.endswith('_poison')}
    hashes={name:hashlib.sha256() for name in decoders}
    started=time.perf_counter()
    # Check beta=0 really ignores an uninitialized/poisoned output tensor.
    q=torch.randn(2,1,8,device='cuda');k=torch.randn(2,8,9,device='cuda')
    a=torch.baddbmm(torch.full((2,1,9),float('nan'),device='cuda'),q,k,beta=0,alpha=.125)
    b=torch.baddbmm(torch.zeros((2,1,9),device='cuda'),q,k,beta=0,alpha=.125)
    assert torch.equal(a,b) and torch.isfinite(a).all()
    for i in range(n):
        ref=teacher(ids[i+4].reshape(1,1),past_key_values=past,position_ids=torch.tensor([[past[0][0].shape[2]]],device='cuda'),use_cache=True)
        past=cache(ref.past_key_values);expected=ref.logits[0,0];outputs={}
        for name,decoder in decoders.items():
            actual=decoder.step(ids[i+4]);assert torch.isfinite(actual).all(),('poison read',name,i)
            outputs[name]=actual;hashes[name].update(actual.detach().cpu().numpy().tobytes())
            row=evidence(actual,expected,ids[i+5:i+6]);s=summaries[name]
            s['max_logit_error']=max(s['max_logit_error'],row['max_logit_error'])
            s['max_relative_l2']=max(s['max_relative_l2'],row['relative_l2'])
            s['max_target_ce_error']=max(s['max_target_ce_error'],row['target_ce_error'])
            s['strict_violation_elements']+=row['strict_violation_elements']
            phase='before_ring_wrap_max_logit' if i<decoder.ring_size else 'after_ring_wrap_max_logit'
            s[phase]=max(s[phase],row['max_logit_error'])
            if row['strict_violation_elements'] and s['first_violation'] is None:s['first_violation']={'prediction':i+1,**row}
        for name,s in repeated.items():
            normal=outputs[name];poisoned=outputs[name+'_poison']
            if not torch.equal(normal,poisoned):s['unequal_vectors']+=1
            s['max_abs_difference']=max(s['max_abs_difference'],float((normal-poisoned).abs().max()))
        if (i+1)%128==0:
            write(root/'progress.json',{'predictions':i+1,'budget':n,'seconds':time.perf_counter()-started,'summaries':summaries,'poison_repeats':repeated})
            print('DIAGNOSTIC',i+1,n,flush=True)
    result={'capacity':capacity,'predictions':n,'seconds':time.perf_counter()-started,'metadata':metadata(),
            'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
            'cublas_workspace_config':os.environ['CUBLAS_WORKSPACE_CONFIG'],'tf32':False,
            'input_ids_sha256':hashlib.sha256(tokens.tobytes()).hexdigest(),'summaries':summaries,'poison_repeats':repeated,
            'logit_stream_hashes':{name:h.hexdigest() for name,h in hashes.items()},'beta_zero_poison_ignored':True,
            'fp64_attention_samples':decoders['chronological_native'].reduction_samples,
            'all_poison_repeats_bitwise_equal':all(r['unequal_vectors']==0 for r in repeated.values())}
    write(root/'complete.json',result)
    print('DETERMINISM_DIAGNOSTIC_COMPLETE',result['all_poison_repeats_bitwise_equal'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--capacity',type=int,default=1024);a=p.parse_args()
    assert os.environ.get('SLURM_JOB_ID')
    for name,digest in json.loads((a.root/'source-sha256.json').read_text()).items():assert hashlib.sha256((a.root/'release'/name).read_bytes()).hexdigest()==digest
    for name,digest in json.loads((a.root/'manifest.json').read_text())['assets'].items():
        h=hashlib.sha256()
        with open(name,'rb') as f:
            for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
        assert h.hexdigest()==digest
    run(a.root,a.capacity)
