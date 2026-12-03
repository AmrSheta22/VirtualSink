"""Validate only sequential control capture; retain original validated training."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from run_prefix_kv import load,sha,write,ASSETS,CAPACITY
from virtualsink.uptraining.prefix_kv import capture,install,PrefixKVDecoder
from virtualsink.uptraining.neox_streaming import NeoXDecoder
from streaming_llm.pos_shift.modify_gpt_neox import enable_gpt_neox_pos_shift_attention
from streaming_llm.kv_cache import StartRecentKVCache

@torch.no_grad()
def main(root):
 started=time.monotonic();meta=json.loads((root/'control-repair.json').read_text());original=Path(meta['original_root'])
 identity=json.loads((original/'identity.json').read_text())
 for filename,value in identity['assets'].items():assert sha(filename)==value
 model=load();prefix=torch.tensor(identity['anchor_token_ids'],device='cuda');pairs=capture(model,prefix)
 torch.save([{'key':k.cpu(),'value':v.cpu()} for k,v in pairs],root/'initial.pt')
 identity.update(initial_sha256=sha(root/'initial.pt'),capture_method='Sequential physical-control NeoXDecoder; corrected frozen control only',training_origin=meta['original_root'],trained_checkpoint_initial_sha256=meta['trained_checkpoint_initial_sha256'])
 write(root/'identity.json',identity)
 physical=NeoXDecoder(model,CAPACITY,4,True)
 for token in prefix:physical.step(token)
 install(model,pairs);virtual=PrefixKVDecoder(model)
 teacher=load();enable_gpt_neox_pos_shift_attention(teacher)
 past=tuple((key[None].clone(),value[None].clone()) for key,value in pairs);cache=StartRecentKVCache(4,1020)
 with np.load(ASSETS/'data/pythia28-test.npz') as data:ids=torch.tensor(data['book000'][:1537],device='cuda')
 max_logit=0.;max_ce=0.;max_oracle=0.
 for i,token in enumerate(ids[:-1]):
  expected=physical.step(token);actual=virtual.step(token)
  ref=teacher(token.reshape(1,1),past_key_values=past,position_ids=torch.tensor([[past[0][0].shape[2]]],device='cuda'),use_cache=True)
  past=cache(ref.past_key_values)
  max_logit=max(max_logit,(actual-expected).abs().max().item());max_oracle=max(max_oracle,(actual-ref.logits[0,0]).abs().max().item())
  target=ids[i+1:i+2];max_ce=max(max_ce,abs(torch.nn.functional.cross_entropy(actual[None],target).item()-torch.nn.functional.cross_entropy(expected[None],target).item()))
  torch.testing.assert_close(actual,expected,atol=.003,rtol=.0001)
  torch.testing.assert_close(actual,ref.logits[0,0],atol=.003,rtol=.0001)
  assert max_ce<.003
  if (i+1)%256==0:print('CONTROL_ORACLE',i+1,max_logit,max_ce,max_oracle,flush=True)
 write(root/'validation.json',{'predictions':1536,'fixed_vs_virtual_max_logit_error':max_logit,'fixed_vs_virtual_max_target_ce_error':max_ce,'independent_cached_oracle_max_logit_error':max_oracle,'elapsed_seconds':time.monotonic()-started,'scope':'Control capture/decoding only. Original trained checkpoint retained; no corrected-initialization training claimed.'})
 print('CONTROL_VALIDATION_PASSED',max_logit,max_ce,max_oracle,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);main(p.parse_args().root)
