"""Inference-only captured four-slot test on existing alternating checkpoints."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from virtualsink.uptraining.native import load_native
from virtualsink.uptraining.alternating_windows import configure, WindowDecoder
from virtualsink.uptraining.frozen_window_sinks import capture_prefix, FrozenSinkDecoder, PhysicalPrefixOracle

REFERENCE = Path('/cluster/users/alex116u1/data/alternating-windows-20261027-r2')
SEEDS = [1729, 2718, 3141]
POLICIES = ['none', 'frozen', 'zero_value']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def prepare(root):
    metadata=json.loads((REFERENCE/'data-manifest.json').read_text())
    for name,expected in metadata['assets'].items():assert sha(name)==expected,name
    checkpoints={}
    for seed in SEEDS:
        folder=REFERENCE/'large'/('alternating-'+str(seed))
        complete=json.loads((folder/'complete.json').read_text());assert complete['steps']==256
        assert complete['identity']['data_manifest_sha256']==sha(REFERENCE/'data-manifest.json')
        checkpoints[str(seed)]={'path':str(folder/'last.pt'),'sha256':sha(folder/'last.pt'),
            'completion_sha256':sha(folder/'complete.json'),'identity':complete['identity']}
    ids=np.memmap(REFERENCE/'data/train.bin',dtype='<u4',mode='r')
    write(root/'identity.json',{'reference':str(REFERENCE),'checkpoints':checkpoints,
        'data_manifest_sha256':sha(REFERENCE/'data-manifest.json'),'assets':metadata['assets'],
        'prefix_token_ids':ids[:4].astype(int).tolist(),'prefix_source':'first four FineWeb training tokens, fixed before test',
        'seeds':SEEDS,'policies':POLICIES,'predictions':400000,'reset_length':8192,'reset_blocks':48,
        'total_budget':'512/2048 including current physical token and four fixed virtual entries',
        'positions':'virtual0..3, physical cache-relative4..; same real-real RoPE distances',
        'training':False,'selection':'fixed final checkpoints; no test-driven tuning'})
    print('FROZEN_IDENTITY_PINNED',flush=True)


def verify(root):
    for name,expected in json.loads((root/'source-sha256.json').read_text()).items():
        assert sha(root/'release'/name)==expected,name
    identity=json.loads((root/'identity.json').read_text())
    assert identity['data_manifest_sha256']==sha(REFERENCE/'data-manifest.json')
    for name,expected in identity['assets'].items():assert sha(name)==expected,name
    return identity


def load(root,seed):
    identity=verify(root);checkpoint=identity['checkpoints'][str(seed)]
    assert sha(checkpoint['path'])==checkpoint['sha256']
    model=load_native(REFERENCE/'model',chunk_size=64);configure(model,'alternating')
    state=torch.load(checkpoint['path'],map_location='cpu')
    assert state['step']==256 and state['identity']==checkpoint['identity']
    model.load_state_dict(state['model']);del state
    for p in model.parameters():p.requires_grad_(False)
    return model.cuda().eval(),identity


def pairs_hash(pairs):
    h=hashlib.sha256()
    for pair in pairs:
        for tensor in pair:h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def gate(root,seed):
    model,identity=load(root,seed);folder=root/'gates'/str(seed);folder.mkdir(parents=True,exist_ok=True)
    prefix=torch.tensor(identity['prefix_token_ids'],device='cuda')
    pairs=capture_prefix(model,prefix);initial_hash=pairs_hash(pairs)
    torch.save([(k.cpu(),v.cpu()) for k,v in pairs],folder/'prefix.pt')
    oracle=PhysicalPrefixOracle(model)
    for token in prefix:oracle.hidden(token)
    for a,b in zip(oracle.cache,pairs):
        for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=.0003,rtol=.0001)
    # Gate uses TRAINING IDs only; no test predictions select the mechanism.
    data=np.memmap(REFERENCE/'data/train.bin',dtype='<u4',mode='r')
    ids=torch.tensor(data[4:4+2177].astype(np.int64),device='cuda')
    decoder=FrozenSinkDecoder(model,pairs)
    actual=torch.cat([decoder.hidden(ids[i:i+64]) for i in range(0,len(ids),64)])
    maximum=0.;ce_error=0.
    for i,token in enumerate(ids):
        expected=oracle.hidden(token)[0]
        torch.testing.assert_close(actual[i],expected,atol=.003,rtol=.0003)
        expected_logits=model.lm_head(expected);actual_logits=model.lm_head(actual[i])
        torch.testing.assert_close(actual_logits,expected_logits,atol=.003,rtol=.0003)
        maximum=max(maximum,(actual_logits-expected_logits).abs().max().item())
        if i+1<len(ids):
            target=ids[i+1:i+2]
            a=torch.nn.functional.cross_entropy(actual_logits[None],target)
            b=torch.nn.functional.cross_entropy(expected_logits[None],target)
            ce_error=max(ce_error,abs(a.item()-b.item()))
        if (i+1)%512==0:print('PHYSICAL_PREFIX_ORACLE',seed,i+1,maximum,ce_error,flush=True)
    assert ce_error<.003
    assert pairs_hash(pairs)==initial_hash
    assert all(not p.requires_grad for p in model.parameters())
    write(folder/'complete.json',{'passed':True,'seed':seed,'predictions':len(ids),'max_logit_error':maximum,
        'max_target_ce_error':ce_error,'prefix_sha256':sha(folder/'prefix.pt'),'tensor_sha256':initial_hash,
        'identity_sha256':sha(root/'identity.json'),'scope':'physical retained training prefix vs four virtual KV slots, across both evictions'})


def decoder_for(model,pairs,policy):
    return WindowDecoder(model) if policy=='none' else FrozenSinkDecoder(model,pairs,zero_values=policy=='zero_value')


@torch.no_grad()
def score(model,pairs,policy,ids,predictions,folder,reset=None):
    losses=np.empty(predictions,dtype=np.float32);decoder=None;began=time.monotonic();usage=None
    for start in range(0,predictions,64):
        if decoder is None or (reset and start%reset==0):decoder=decoder_for(model,pairs,policy)
        end=min(start+64,predictions)
        batch=torch.tensor(ids[start:end+1].copy(),device='cuda')
        h=decoder.hidden(batch[:-1]);logits=model.lm_head(h).float()
        values=torch.nn.functional.cross_entropy(logits,batch[1:],reduction='none')
        assert torch.isfinite(values).all();losses[start:end]=values.cpu().numpy()
        if policy!='none':
            # usage_sum is cumulative within each decoder; account for reset blocks
            if end==predictions or (reset and end%reset==0):
                usage=decoder.usage_sum.clone() if usage is None else usage+decoder.usage_sum
        if end%8192==0:print('SCORE',policy,'reset' if reset else 'stream',end,predictions,float(losses[:end].mean()),flush=True)
    folder.mkdir(parents=True,exist_ok=True);np.save(folder/'losses.npy',losses,allow_pickle=False)
    regions={'all':0,'post2048':2048,'beyond20480':20480}
    metrics={name:{'ce':float(losses[left:].astype(np.float64).mean()),
                   'ppl':math.exp(float(losses[left:].astype(np.float64).mean()))} for name,left in regions.items()}
    retained=sum(k.numel()+v.numel() for k,v in decoder.cache)
    if policy!='none':retained+=sum(k.numel()+v.numel() for k,v in decoder.prefix)
    result={'predictions':predictions,'metrics':metrics,'reset_every':reset,'elapsed_seconds':time.monotonic()-began,
        'target_ids_sha256':hashlib.sha256(np.asarray(ids[1:predictions+1],dtype='<i8').tobytes()).hexdigest(),
        'retained_kv_elements':retained,'losses_sha256':sha(folder/'losses.npy')}
    if usage is not None:
        result['mean_virtual_attention_by_layer_head_slot']=(usage/predictions).cpu().tolist()
        result['mean_virtual_mass']=(usage/predictions).sum(-1).mean().item()
    # Post regions for reset mode are only global slices, not post-eviction
    # interpretations; the reset comparison's primary metric is overall CE.
    return result


@torch.no_grad()
def evaluate(root,seed):
    model,identity=load(root,seed);gate_folder=root/'gates'/str(seed)
    proof=json.loads((gate_folder/'complete.json').read_text());assert proof['passed']
    assert proof['identity_sha256']==sha(root/'identity.json')
    assert proof['prefix_sha256']==sha(gate_folder/'prefix.pt')
    pairs=[(k.cuda(),v.cuda()) for k,v in torch.load(gate_folder/'prefix.pt',map_location='cpu')]
    assert pairs_hash(pairs)==proof['tensor_sha256'];initial=pairs_hash(pairs)
    ids=np.load(REFERENCE/'data/test.npy',mmap_mode='r')
    for policy in POLICIES:
        out=root/'results'/str(seed)/policy;out.mkdir(parents=True,exist_ok=True)
        if (out/'complete.json').exists():continue
        torch.cuda.reset_peak_memory_stats()
        streaming=score(model,pairs,policy,ids,400000,out/'stream')
        reset=score(model,pairs,policy,ids,48*8192,out/'reset',reset=8192)
        assert pairs_hash(pairs)==initial
        write(out/'complete.json',{'seed':seed,'policy':policy,'stream':streaming,'reset':reset,
            'identity_sha256':sha(root/'identity.json'),'prefix_tensor_sha256':initial,
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'training':False})


def report(root):
    identity=verify(root);results={};deltas={}
    for seed in SEEDS:
        records={}
        for policy in POLICIES:
            folder=root/'results'/str(seed)/policy
            row=json.loads((folder/'complete.json').read_text());assert row['identity_sha256']==sha(root/'identity.json')
            for mode,n in [('stream',400000),('reset',393216)]:
                x=np.load(folder/mode/'losses.npy');assert len(x)==n and np.isfinite(x).all()
                assert sha(folder/mode/'losses.npy')==row[mode]['losses_sha256']
                assert abs(x.astype(np.float64).mean()-row[mode]['metrics']['all']['ce'])<1e-10
            records[policy]=row
        for mode in ['stream','reset']:
            assert len({r[mode]['target_ids_sha256'] for r in records.values()})==1
        results[str(seed)]=records
        deltas[str(seed)]={mode:records['frozen'][mode]['metrics']['all']['ce']-records['none'][mode]['metrics']['all']['ce'] for mode in ['stream','reset']}
    aggregates={policy:{mode:{'ce':float(np.mean([results[str(s)][policy][mode]['metrics']['all']['ce'] for s in SEEDS]))} for mode in ['stream','reset']} for policy in POLICIES}
    for row in aggregates.values():
        for metric in row.values():metric['ppl']=math.exp(metric['ce'])
    write(root/'report.json',{'identity':identity,'results':results,'aggregate':aggregates,'paired_ce_deltas':deltas,
        'limitations':['same three adapted checkpoints and previously inspected corpus','capture from training-only prefix; no test prefix fitting',
            'fixed virtual KV inserted after training; this is not sink-aware training','four slots reduce recent physical context by four entries per layer',
            'inference-only intervention; no claim of longer usable retrieval range']})
    lines=['# Frozen four-slot alternating-window test','','No training. Lower perplexity is better.','',
        '| Policy | Continuous400K PPL | Reset8192 PPL |','|---|---:|---:|']
    for p,row in aggregates.items():lines.append(f"| {p} | {row['stream']['ppl']:.5f} | {row['reset']['ppl']:.5f} |")
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('ALL_THREE_SEEDS_AND_LOSSES_VERIFIED',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','gate','evaluate','report']);p.add_argument('--root',type=Path,required=True)
    args=p.parse_args();assert os.environ.get('SLURM_JOB_ID')
    if args.mode in ['gate','evaluate']:
        assert torch.cuda.is_available();torch.set_num_threads(4)
        globals()[args.mode](args.root,SEEDS[int(os.environ['SLURM_ARRAY_TASK_ID'])])
    else:globals()[args.mode](args.root)


if __name__=='__main__':main()
