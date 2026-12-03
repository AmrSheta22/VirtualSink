"""One scientific book, same frozen donor-prefix intervention as the prior probe."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
import qwen_cross_book_prefix as prior


def modules(root):
    p=json.loads((root/'plan.json').read_text())
    assert prior.sha(__file__)==p['science_runner_sha256']
    return prior.modules(root)


def natural(root):
    m,parent,p=modules(root);torch=m.torch;doc=p['targets'][0];ids=torch.tensor(prior.tokens(m,doc)[:p['predictions']+1].copy(),device='cuda')
    model=m.base(parent)
    from run_streaming_replication import QwenDecoder
    decoder=QwenDecoder(model,1024,4,True);v=m.np.empty(p['predictions'],dtype='<f8');start=time.monotonic()
    for i in range(len(v)):
        logits=decoder.step(ids[i]);assert torch.isfinite(logits).all();v[i]=torch.nn.functional.cross_entropy(logits[None],ids[i+1:i+2]).item()
        if (i+1)%512==0:print('NATURAL_SCORED',i+1,flush=True)
    assert m.np.isfinite(v).all();folder=root/'references'/doc['key'];folder.mkdir(parents=True,exist_ok=False);m.np.save(folder/'losses.npy',v)
    prior.write(folder/'complete.json',{'predictions':len(v),'loss_sha256':prior.sha(folder/'losses.npy'),'ce':float(v.mean()),'elapsed_seconds':time.monotonic()-start})
    prior.write(folder/'identity.json',{'book':doc,'policy':'natural','model':p['model'],'plan_sha256':prior.sha(root/'plan.json'),'cache_saved':1024,'cache_transient':1025,'cache_reset':True})


def gate(root):
    m,parent,p=modules(root);torch=m.torch
    from virtualsink.uptraining.qwen_full_kv import install,Decoder,DeltaReference
    from virtualsink.uptraining.frozen_window_sinks import capture_prefix
    from run_streaming_replication import QwenDecoder
    model=m.base(parent);ids=torch.tensor(prior.tokens(m,p['targets'][0])[:1158].copy(),device='cuda');pairs=capture_prefix(model,ids[:4]);baseline=QwenDecoder(model,1024,4,True)
    for token in ids[:4]:baseline.step(token)
    install(model,pairs,1024,'frozen');decoder=Decoder(model);maximum=0.
    for i in range(4,1157):
        error=m.finite_errors(decoder.step(ids[i]),baseline.step(ids[i]),ids[i+1:i+2])[2];maximum=max(maximum,error);assert error<.003
        if (i-3)%256==0:print('OWN_GATE',i-3,maximum,flush=True)
    gates=[]
    for doc in p['donors']:
        pairs=capture_prefix(model,torch.tensor(prior.tokens(m,doc)[:4].copy(),device='cuda'));install(model,pairs,1024,'frozen');a=Decoder(model);b=DeltaReference(model,pairs);maxlogit=maxce=0.
        for i in range(4,1157):
            x=a.step(ids[i]);y=b.step(ids[i]);error=m.finite_errors(x,y,ids[i+1:i+2]);maxlogit=max(maxlogit,error[0]);maxce=max(maxce,error[2]);torch.testing.assert_close(x,y,atol=.003,rtol=.0001)
            if (i-3)%256==0:print('DONOR_GATE',doc['key'],i-3,maxlogit,flush=True)
        gates.append({'book':doc['key'],'predictions':1153,'max_logit_error':maxlogit,'max_target_ce_error':maxce})
    prior.write(root/'validation.json',{'same_content_gate_passed':True,'same_content_retained_prefix_max_ce':maximum,'donor_gates':gates,'atol':.003,'rtol':.0001,'plan_sha256':prior.sha(root/'plan.json')})


def report(root):
    import numpy as np
    p=json.loads((root/'plan.json').read_text());book=p['targets'][0]['key'];vals={'natural':np.load(root/'references'/book/'losses.npy')}
    for index,case in enumerate(p['cases']):vals[case['policy']]=prior.check(root,index,np)
    result={'book':p['targets'][0],'model':p['model'],'plan_sha256':prior.sha(root/'plan.json'),'regions':{},'scope':'One reused-source scientific book, frozen inference, three fixed foreign-prefix sequences. No model/corpus generality or significance claim.'}
    for region,s in prior.region_slices().items():
        ce={policy:float(v[s].mean()) for policy,v in vals.items()};donor=float(np.mean([ce['donor'+str(k)] for k in range(3)]))
        result['regions'][region]={'ce':ce,'ppl':{k:float(np.exp(v)) for k,v in ce.items()},'donor_average_ppl':float(np.exp(donor)),'donor_vs_natural_ppl_percent':float(100*np.expm1(donor-ce['natural'])),'donor_vs_fifo_ppl_percent':float(100*np.expm1(donor-ce['fifo']))}
    prior.write(root/'statistics.json',result);print('SCIENCE_PROBE_COMPLETE five new swap/FIFO cells plus natural baseline',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['all','natural','gate','cell','report']);p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int);a=p.parse_args();assert os.environ.get('SLURM_JOB_ID')
    if a.mode=='all':
        for mode in ['natural','gate']:subprocess.run([sys.executable,__file__,mode,'--root',str(a.root)],check=True)
        for index in range(5):subprocess.run([sys.executable,__file__,'cell','--root',str(a.root),'--index',str(index)],check=True)
        subprocess.run([sys.executable,__file__,'report','--root',str(a.root)],check=True)
    elif a.mode=='natural':natural(a.root)
    elif a.mode=='gate':gate(a.root)
    elif a.mode=='cell':modules(a.root);prior.cell(a.root,a.index)
    else:report(a.root)
