"""Retokenize pinned training pools, preserve paired streams and heldout texts."""
import gzip,hashlib,json,re,urllib.request,zipfile
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from run_prefix_kv import sha,write
from qwen_mixture_scale_plan import MODELS,SEEDS,BLOCK

BASE=Path('/cluster/users/alex116u1/data')
POOL=BASE/'pythia-kv-diversity-volume-20261109-v1/data'
PARENT=BASE/'pythia-kv-diversity-volume-20261109-r2-storage'
REFERENCE=BASE/'pythia-weighted-mixture-optimization-20261119-v2'
RAW_REFERENCE=BASE/'pythia-weighted-mixture-optimization-20261119-v1/data'
TRANSFER=BASE/'kv-transfer-20261108-v1'

def canonical(text):return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()
def shingles(text):
    words=re.findall('[a-z0-9]+',text.lower())
    return {hashlib.blake2b(' '.join(words[i:i+5]).encode(),digest_size=8).digest() for i in range(max(0,len(words)-4))}
def overlap(a,b):return len(a&b)>=256 and len(a&b)/max(1,min(len(a),len(b)))>=.3

def prepare(root):
    assert not (root/'prepared.json').exists()
    old=json.loads((PARENT/'prepared.json').read_text());reference=json.loads((REFERENCE/'prepared.json').read_text())
    data=root/'data';data.mkdir(exist_ok=True);assets={};models={}
    for size,(repo,rev) in MODELS.items():
        path=BASE/'phase3-k80-20260909/hf-cache/hub'/('models--'+repo.replace('/','--'))/'snapshots'/rev
        info={'repo':repo,'revision':rev,'path':str(path),'assets':{}}
        for p in sorted(path.iterdir()):
            if p.suffix in ['.safetensors','.json']:
                info['assets'][str(p)]=sha(p);assets[str(p)]=sha(p)
        assert any(p.endswith('.safetensors') for p in info['assets']);models[size]=info
    a=Path(models['05']['path']);b=Path(models['15']['path'])
    assert json.loads((a/'tokenizer.json').read_text())==json.loads((b/'tokenizer.json').read_text()),'Require exact tokenizer parity'
    configs={size:json.loads((Path(info['path'])/'config.json').read_text()) for size,info in models.items()}
    assert configs['05']['eos_token_id']==configs['15']['eos_token_id']
    tokenizer=Tokenizer.from_file(str(a/'tokenizer.json'));eos=configs['05']['eos_token_id']
    with zipfile.ZipFile(BASE/'kv-transfer-data-20261108-v1/data/longbench-data.zip') as z:
        name=next(n for n in z.namelist() if n.endswith('qasper.jsonl'))
        scientific={canonical(row['context']):row['context'] for row in map(json.loads,z.read(name).decode().splitlines())}
    documents={'dev':[],'test':[]};heldout=[];heldhash=set();raw_docs={'dev':{},'test':{}}
    # Fixed reference texts; no new loss-based document selection.
    for phase in ['dev','test']:
        for row in reference['books'][phase]:
            if phase=='test':text=(RAW_REFERENCE/(row['key']+'.txt')).read_text()
            elif row['domain']=='books':text=(POOL/row['source'].replace('/','-')).read_text()
            elif row['domain']=='science':text=scientific[row['canonical_sha256']]
            else:continue
            assert canonical(text)==row['canonical_sha256'];raw_docs[phase][row['key']]=(row,text)
    general=[row for row in reference['books']['dev'] if row['domain']=='general'];wanted={row['source']['record']:row for row in general};source=general[0]['source']
    url=f'https://huggingface.co/datasets/{source["repo"]}/resolve/{source["revision"]}/{source["path"]}'
    with urllib.request.urlopen(url,timeout=180) as response,gzip.GzipFile(fileobj=response) as gz:
        for index,line in enumerate(gz):
            if index in wanted:
                row=wanted.pop(index);text=json.loads(line)['text'];assert canonical(text)==row['canonical_sha256'];raw_docs['dev'][row['key']]=(row,text)
            if not wanted:break
    assert not wanted
    for phase in ['dev','test']:
        for row in reference['books'][phase]:
            original,text=raw_docs[phase][row['key']];ids=tokenizer.encode(text).ids
            n=min(8192 if row['domain']=='books' else 2040,len(ids)-1)
            assert n>=2048 if row['domain']=='books' else n>=1280
            key=row['key'];raw=data/(phase+'-'+key+'.txt');raw.write_text(text);path=data/(phase+'-'+key+'.npy');np.save(path,np.asarray(ids[:n+1],dtype='<i8'))
            docs={'key':key,'domain':row['domain'],'source':row['source'],'canonical_sha256':canonical(text),'text_sha256':sha(raw),'tokens':{'qwen':{'path':str(path),'sha256':sha(path),'tokens':n+1}},'predictions':n,'full_tokens':len(ids),'raw_path':str(raw)}
            documents[phase].append(docs);assets[str(raw)]=sha(raw);assets[str(path)]=sha(path);heldhash.add(canonical(text));heldout.append(shingles(text))
    # Exclude historical Qwen confirmation scientific contexts from any extension.
    previous=json.loads((TRANSFER/'data-manifest.json').read_text())
    for row in previous['scientific']:
        key=row['source']['canonical_context_sha256'];heldhash.add(key);heldout.append(shingles(scientific[key]))
    source_records={};exclusions=[];pools=[];maxblocks=[2731,2731,2730]
    for domain,count in zip(['books','general','science'],maxblocks):
        target=(count+1)*BLOCK;ids=[];records=[];seen=set()
        def accept(text,source):
            h=canonical(text)
            if h in seen:return
            seen.add(h)
            fp=shingles(text)
            if h in heldhash or any(overlap(fp,x) for x in heldout):exclusions.append({'domain':domain,'source':source,'reason':'heldout_overlap'});return
            encoded=tokenizer.encode(text).ids;ids.extend(encoded);ids.append(eos);records.append({'source':source,'canonical_sha256':h,'text_sha256':hashlib.sha256(text.encode()).hexdigest(),'tokens':len(encoded)})
        if domain=='books':
            for row in old['training_sources']['books']:
                p=POOL/row['source'].replace('/','-');assert sha(p)==row['text_sha256'];assets[str(p)]=sha(p);accept(p.read_text(),row['source'])
                if len(ids)>=target:break
        else:
            raw=POOL/(domain+'-consumed.jsonl');assert sha(raw)==old['assets'][str(raw)];assets[str(raw)]=sha(raw)
            for line in raw.read_text().splitlines():
                row=json.loads(line);accept(row['text'],row['source'])
                if len(ids)>=target:break
        if len(ids)<target and domain=='science':
            import pyarrow.parquet as pq
            p=POOL/'arxiv-train-00000.parquet';assert sha(p)==old['assets'][str(p)];assets[str(p)]=sha(p);index=0
            for batch in pq.ParquetFile(p).iter_batches(batch_size=64,columns=['article']):
                for text in batch.column(0).to_pylist():
                    if isinstance(text,str) and text.strip():accept(text,{**old['pins']['science_train'],'record':index})
                    index+=1
                    if len(ids)>=target:break
                if len(ids)>=target:break
        if len(ids)<target and domain=='general':
            pin=old['pins']['general'];path='en/c4-train.00000-of-01024.json.gz'
            with urllib.request.urlopen(f'https://huggingface.co/datasets/{pin["repo"]}/resolve/{pin["revision"]}/{path}',timeout=180) as response,gzip.GzipFile(fileobj=response) as gz:
                for index,line in enumerate(gz):
                    row=json.loads(line);accept(row['text'],{**pin,'path':path,'record':index,'url':row['url']})
                    if len(ids)>=target:break
        assert len(ids)>=target,(domain,len(ids),target)
        path=data/(domain+'.bin');np.asarray(ids[:target],dtype='<i8').tofile(path);pools.append(path);assets[str(path)]=sha(path);source_records[domain]=records
        print('QWEN_POOL',domain,len(records),len(ids),'retained',target,flush=True)
    mapped=[np.memmap(p,dtype='<i8',mode='r') for p in pools];streams={}
    for seed in SEEDS:
        domain_orders=[np.random.RandomState(seed+10000*d).permutation(np.arange(1,n+1)) for d,n in enumerate(maxblocks)];used=[0,0,0];desired=[]
        for i in range(8192):
            d=i%3;desired.append((d,int(domain_orders[d][used[d]])));used[d]+=1
        path=data/f'mixture-{seed}.bin';order=np.random.RandomState(seed).permutation(np.arange(1,8193));out=np.memmap(path,dtype='<i8',mode='w+',shape=(8193*BLOCK,));out[:BLOCK]=mapped[0][:BLOCK]
        for dst,(d,block) in zip(order,desired):out[dst*BLOCK:(dst+1)*BLOCK]=mapped[d][block*BLOCK:(block+1)*BLOCK]
        out.flush();del out;check=np.memmap(path,dtype='<i8',mode='r')
        for dst,(d,block) in zip(order,desired):assert np.array_equal(check[dst*BLOCK:(dst+1)*BLOCK],mapped[d][block*BLOCK:(block+1)*BLOCK])
        wanted=data/f'mixture-{seed}-semantic.npy';np.save(wanted,np.asarray(desired,dtype='<i8'));assets[str(path)]=sha(path);assets[str(wanted)]=sha(wanted);streams[str(seed)]={'path':str(path),'semantic_path':str(wanted),'blocks':8192,'domain_blocks':maxblocks}
    prefix=np.memmap(pools[0],dtype='<i8',mode='r')[:4].astype(int).tolist()
    prepared={'models':models,'streams':streams,'books':documents,'training_sources':source_records,'assets':assets,'prefix_token_ids':prefix,'tokenizer_exact_parity':True,'overlap_exclusions':exclusions,'source_sha256':sha(root/'source-sha256.json'),'design_sha256':sha(root/'design.json'),'heldout_scope':'Fixed reference documents previously evaluated with Pythia, not claimed globally unexamined. No outcomes used for document selection; disjoint pinned training texts.'}
    write(root/'prepared.json',prepared)
    for size in MODELS:
        arm=root/('size'+size);arm.mkdir(exist_ok=True);(arm/'qwen').mkdir(exist_ok=True)
        for name in ['release','source-sha256.json','hf-reference-dependencies']:(arm/name).symlink_to(root/name,target_is_directory=name!='source-sha256.json')
        write(arm/'data-manifest.json',{'models':{'qwen':models[size]},'assets':{**assets},'qwen_train_path':str(pools[0]),'qwen_dev':documents['dev'],'pg19':[r for r in documents['test'] if r['domain']=='books'],'scientific':[r for r in documents['test'] if r['domain']=='science'],'qwen_original_prefix':prefix,'training_prefixes':{'qwen':[prefix,prefix]},'prepared_sha256':sha(root/'prepared.json')})
    print('PREPARED_QWEN_SHARED_16M_MIXTURE',flush=True)
