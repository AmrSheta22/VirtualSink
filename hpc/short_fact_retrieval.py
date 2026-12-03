"""Small frozen synthetic retrieval screen; no optimization or checkpoint writes."""
import argparse,gc,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def write(path,data):
    tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False));tmp.replace(path)

def build_plan(tok):
    codes=['A','B','C','D'];candidate=[tok.encode(' '+c).ids for c in codes]
    assert all(len(x)==1 for x in candidate);candidate=[x[0] for x in candidate];assert len(set(candidate))==4
    preamble=tok.encode('This document contains a reference note followed by unrelated observations. The note appears below.\n').ids;assert len(preamble)>8
    sentences=['The path wound gently through a quiet valley beside the river.','The morning light fell across the fields and the distant hills.','A small wooden bridge stood near the edge of the village.','The trees moved slowly in the wind while the water flowed past.','The afternoon remained calm and the travelers continued along the road.','Clouds gathered above the mountains before drifting toward the coast.']
    conditions=[('near32',32,1024,True),('within512',512,1024,True),('far1152',1152,1024,True),('far1152_large',1152,2048,True),('absent1152',1152,1024,False)];rows=[]
    for context,cabinet in enumerate(['amber','cobalt']):
        rng=np.random.RandomState(12112026+context);filler=tok.encode('\n'.join(sentences[i] for i in rng.randint(0,len(sentences),256))).ids;assert len(filler)>1200
        query=tok.encode('\nThe secret access code for the '+cabinet+' cabinet is').ids
        for answer_index,code in enumerate(codes):
            fact=tok.encode('\nThe secret access code for the '+cabinet+' cabinet is '+code+'.\n').ids
            assert fact.count(candidate[answer_index])==1
            neutral=(tok.encode('\nThe weather was calm and the road was quiet.\n').ids*8)[:len(fact)]
            for name,gap,capacity,present in conditions:
                tokens=preamble+(fact if present else neutral)+filler[:gap]+query;start=len(preamble);end=start+len(fact)-1;code_index=start+fact.index(candidate[answer_index]);cutoff=len(tokens)-1-(capacity-4)
                assert len(tokens)<2048 and start>=4
                if present:assert (start>=cutoff)==(name!='far1152')
                rows.append({'id':f'context{context}-{code}-{name}','context':context,'answer':code,'answer_index':answer_index,'condition':name,'capacity':capacity,'filler_gap':gap,'fact_present':present,'fact_start':start,'fact_end':end,'code_token_index':code_index if present else None,'fact_directly_in_attention':present and start>=cutoff,'tokens':tokens,'token_sha256':hashlib.sha256(np.asarray(tokens,dtype='<i8').tobytes()).hexdigest()})
    for context in [0,1]:
        absent=[r for r in rows if r['context']==context and r['condition']=='absent1152'];assert len({r['token_sha256'] for r in absent})==1
        for condition,_,_,_ in conditions:
            assert sorted(r['answer'] for r in rows if r['context']==context and r['condition']==condition)==codes
    return {'codes':codes,'candidate_token_ids':candidate,'preamble':preamble,'trials_per_condition':8,'independent_backgrounds':2,'conditions':[x[0] for x in conditions],'rows':rows,'metric':'next-token forced choice among four fixed single-token codes; chance25%; also unconstrained next-token accuracy and target log-probability','qualification':'Fast parallel evaluation must match actual streaming for near32/far1152/far1152_large on fixed context0/codeA for every policy: all4candidate log-probabilities within.003 and identical forced-choice prediction. Original checkpoint qualification flags remain unchanged.','limits':'Toy screen,2backgrounds×4balanced code assignments; not8independent real documents. No significance/general QA/serving claims. Capacity intervention also changes cache-relative virtual positions.'}

def prepare(root,parent):
    metadata=json.loads((parent/'prepared.json').read_text());model=metadata['model'];tokenizer=Path(model['path'])/'tokenizer.json';tok=Tokenizer.from_file(str(tokenizer));plan=build_plan(tok)
    assert sha(parent/'initial.pt')==metadata['initial_sha256']
    for name,expected in metadata['assets'].items():
        if name.endswith('/manifest.json') and 'streamingllm-replication' in name:assert sha(name)==expected
    assert sha(tokenizer)==metadata['assets'][str(tokenizer)]
    pins={str(tokenizer):sha(tokenizer),str(parent/'initial.pt'):sha(parent/'initial.pt'),str(parent/'source-sha256.json'):sha(parent/'source-sha256.json')}
    for p in Path(model['path']).iterdir():
        if p.name in ['config.json','model.safetensors']:
            expected=metadata['assets'].get(str(p));assert expected and sha(p)==expected;pins[str(p)]=expected
    assert str(Path(model['path'])/'model.safetensors') in pins
    checkpoints={}
    for policy in ['books-1024-1729','mixture-1024-1729']:
        folder=parent/'training'/policy;summary=json.loads((folder/'summary.json').read_text());oracle=json.loads((folder/'oracle.json').read_text());assert oracle['cached_oracle_passed'] and oracle['mixed_original_thresholds_passed'];assert sha(folder/'final.pt')==summary['final_sha256'];checkpoints[policy]={'path':str(folder/'final.pt'),'sha256':summary['final_sha256'],'qualification':oracle,'summary':summary}
    write(root/'plan.json',plan);write(root/'manifest.json',{'model':model,'parent':str(parent),'pins':pins,'checkpoints':checkpoints,'policies':['natural','frozen','books-1024-1729','mixture-1024-1729'],'seed_selection':'First prespecified seed and first token budget, not chosen from retrieval outcomes','cache':'1024saved/1025transient,4prefix+1020recent; largecontrol2048/2049','positions':'prefixRoPE0..3/cache-relative query/recent','decoder':'Unchanged PrefixKVDecoder masked parallel math; NaturalCommon actualfirst4; production streaming spot checks','initializer':'Original parallel-captured first4TRAIN token KV; natural retains first4neutral prompt tokens','objective':'Existing final1024 checkpoints, full-blockCE, no new optimization','plan_sha256':sha(root/'plan.json'),'script_sha256':sha(__file__),'no_ppr_changes':True})
    print('PREPARED',len(plan['rows']),'prompts/policy',flush=True)

@torch.no_grad()
def worker(root,parent,slot):
    sys.path[:0]=[str(parent/'release/hpc'),str(parent/'release/src')]
    from run_kv_factorial import setup,verify_sources,backbone_hash
    import run_kv_factorial as factorial
    from transformers import AutoModelForCausalLM
    from run_pythia_cache_intervention import NaturalCommon
    from virtualsink.uptraining.prefix_kv import PrefixKVDecoder
    from virtualsink.uptraining.neox_streaming import NeoXDecoder
    verify_sources(parent);torch.set_num_threads(4);assert torch.cuda.device_count()==1
    manifest=json.loads((root/'manifest.json').read_text());plan=json.loads((root/'plan.json').read_text());assert sha(root/'plan.json')==manifest['plan_sha256'] and sha(__file__)==manifest['script_sha256']
    factorial.load=lambda:AutoModelForCausalLM.from_pretrained(manifest['model']['path'],torch_dtype=torch.float32,local_files_only=True,use_safetensors=True).cuda().eval()
    tok=Tokenizer.from_file(str(Path(manifest['model']['path'])/'tokenizer.json'));model,_=setup(parent);model.requires_grad_(False);basehash=backbone_hash(model)
    names=[(f'gpt_neox.layers.{i}.attention.virtual_{kind}',getattr(layer.attention,'virtual_'+kind)) for i,layer in enumerate(model.gpt_neox.layers) for kind in ['keys','values']]
    initial={name:p.detach().clone() for name,p in names};candidates=torch.tensor(plan['candidate_token_ids'],device='cuda');policies=manifest['policies'][slot*2:slot*2+2];start=time.monotonic()
    for policy in policies:
        state=initial
        if policy in manifest['checkpoints']:
            item=manifest['checkpoints'][policy];assert sha(item['path'])==item['sha256'];model.load_state_dict(torch.load(item['path'],map_location='cpu'),strict=False);state={n:p.detach().clone() for n,p in names}
        else:
            for name,p in names:p.copy_(initial[name])
        if policy=='natural':
            primer=NeoXDecoder(model,1024,4,True)
            for token in plan['preamble'][:4]:primer.step(torch.tensor(token,device='cuda'))
            for layer,(k,v) in zip(model.gpt_neox.layers,primer.cache):layer.attention.virtual_keys.copy_(k[0]);layer.attention.virtual_values.copy_(v[0])
            state={n:p.detach().clone() for n,p in names};del primer
        def reset(capacity):
            for n,p in names:p.copy_(state[n])
            for layer in model.gpt_neox.layers:layer.attention.virtual_capacity=capacity;layer.attention.observe_virtual=False
        def parallel(row):
            reset(row['capacity']);tokens=row['tokens'][4:] if policy=='natural' else row['tokens'];logits=model(torch.tensor(tokens,device='cuda')[None],use_cache=False).logits[0,-1].clone();assert torch.isfinite(logits).all();return logits
        def stream(row):
            reset(row['capacity']);decoder=NaturalCommon(model,row['capacity']) if policy=='natural' else PrefixKVDecoder(model,row['capacity'])
            for token in row['tokens']:logits=decoder.step(torch.tensor(token,device='cuda'))
            assert torch.isfinite(logits).all();return logits
        parity=[]
        for condition in ['near32','far1152','far1152_large']:
            row=next(r for r in plan['rows'] if r['context']==0 and r['answer']=='A' and r['condition']==condition);a=parallel(row);b=stream(row);delta=float((a.log_softmax(-1)[candidates]-b.log_softmax(-1)[candidates]).abs().max());same=int(a[candidates].argmax())==int(b[candidates].argmax());proof={'condition':condition,'candidate_logprob_max_error':delta,'forced_choice_same':same,'full_logit_max_error':float((a-b).abs().max())};parity.append(proof);write(root/f'parity-{policy}.json',parity);print('PARITY',policy,proof,flush=True)
            assert delta<.003 and same,'Fast retrieval screen not numerically admitted; preserve failure and stop'
        rows=[]
        for row in plan['rows']:
            logits=parallel(row);choice=int(logits[candidates].argmax());answer=row['answer_index'];probs=logits[candidates].softmax(-1);record={k:v for k,v in row.items() if k!='tokens'}
            record.update(policy=policy,predicted_choice=plan['codes'][choice],correct=choice==answer,candidate_prob_correct=float(probs[answer]),target_logprob=float(logits.log_softmax(-1)[candidates[answer]]),greedy_token=tok.decode([int(logits.argmax())]),greedy_correct=int(logits.argmax())==int(candidates[answer]),candidate_logits=logits[candidates].cpu().tolist())
            assert all(torch.equal(p,state[n]) for n,p in names),'Static prefix unexpectedly changed';rows.append(record)
        assert backbone_hash(model)==basehash and all(p.grad is None for p in model.parameters())
        write(root/f'results-{policy}.json',{'policy':policy,'rows':rows,'parity':parity,'backbone_unchanged':True,'prefix_unchanged_during_scoring':True,'checkpoint':manifest['checkpoints'].get(policy),'elapsed_seconds':time.monotonic()-start});print('POLICY_COMPLETE',policy,len(rows),flush=True)
    write(root/f'worker{slot}-complete.json',{'policies':policies,'elapsed_seconds':time.monotonic()-start})

def report(root):
    manifest=json.loads((root/'manifest.json').read_text());summary={}
    for policy in manifest['policies']:
        item=json.loads((root/f'results-{policy}.json').read_text());assert len(item['rows'])==40 and item['backbone_unchanged'];summary[policy]={}
        for condition in json.loads((root/'plan.json').read_text())['conditions']:
            rows=[x for x in item['rows'] if x['condition']==condition];assert len(rows)==8
            summary[policy][condition]={'correct':sum(x['correct'] for x in rows),'n':8,'accuracy_percent':100*sum(x['correct'] for x in rows)/8,'greedy_correct':sum(x['greedy_correct'] for x in rows),'mean_candidate_probability':float(np.mean([x['candidate_prob_correct'] for x in rows])),'mean_target_logprob':float(np.mean([x['target_logprob'] for x in rows]))}
        assert summary[policy]['absent1152']['correct']==2,'Balanced no-fact sanity control must be25%'
    write(root/'statistics.json',{'summary':summary,'scope':'8counterbalanced assignments/2backgrounds; forced4choicechance25%; descriptive toy screen only; no training, significance or serving claim','manifest':manifest});print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','worker','report']);p.add_argument('--root',type=Path,required=True);p.add_argument('--parent',type=Path);p.add_argument('--slot',type=int);a=p.parse_args();assert os.environ.get('SLURM_JOB_ID')
    prepare(a.root,a.parent) if a.mode=='prepare' else worker(a.root,a.parent,a.slot) if a.mode=='worker' else report(a.root)
