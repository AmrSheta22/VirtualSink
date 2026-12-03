"""Outcome-blind domain pools and disjoint length-selected evaluation documents."""
import gzip,hashlib,json,re,shutil,urllib.request,zipfile
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from run_prefix_kv import ASSETS,sha,write
from kv_diversity_plan import *
SCALE=Path('/cluster/users/alex116u1/data/pythia-kv-scale-20261106')
FAC=Path('/cluster/users/alex116u1/data/pythia-kv-factorial-20261104-streaming-followup')
TRANSFER=Path('/cluster/users/alex116u1/data/kv-transfer-data-20261108-v1')

def canonical(text):return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()
def shingles(text):
    w=re.findall(r'[a-z0-9]+',text.lower())
    return {hashlib.blake2b(' '.join(w[i:i+5]).encode(),digest_size=8).digest() for i in range(max(0,len(w)-4))}
def overlap(a,b):
    common=len(a&b)
    return common>=256 and common/max(1,min(len(a),len(b)))>=.3

def prepare(root):
    import pyarrow.parquet as pq
    from run_kv_factorial import verify_sources
    verify_sources(root);design=json.loads((root/'design.json').read_text());assert design['cases']==cases() and design['pins']==PINS and design['protocol_sha256']==sha(root/'PROTOCOL.md')
    assert not (root/'prepared.json').exists()
    data=root/'data';data.mkdir(exist_ok=True);old=json.loads((ASSETS/'manifest.json').read_text());scale=json.loads((SCALE/'prepared.json').read_text());fac=json.loads((FAC/'prepared.json').read_text());transfer=json.loads((TRANSFER/'data-manifest.json').read_text())
    tokenizer=Path(old['models']['pythia410']['path'])/'tokenizer.json';tok=Tokenizer.from_file(str(tokenizer));eos=tok.token_to_id('<|endoftext|>');assert eos is not None
    assets={str(tokenizer):sha(tokenizer)}
    for p in [ASSETS/'manifest.json',ASSETS/'data/pythia410-validation.bin',ASSETS/'data/pythia28-test.npz',SCALE/'prepared.json',FAC/'prepared.json',TRANSFER/'data-manifest.json']+[ASSETS/'data'/f'{s}-files.txt' for s in ['train','test','validation']]:assets[str(p)]=sha(p)
    for p in Path(old['models']['pythia410']['path']).iterdir():
        if p.name in ['model.safetensors','config.json']:assets[str(p)]=sha(p)
    for name in ['streaming_llm/pos_shift/modify_gpt_neox.py','streaming_llm/kv_cache.py']:
        p=ASSETS/'upstream'/name;assets[str(p)]=sha(p)
    shutil.copyfile(SCALE/'initial.pt',root/'initial.pt');assert sha(root/'initial.pt')==scale['initial_sha256']
    excluded=[];seen=set();book_fingerprints=[];heldout=[];book_sources=[]
    def download(url,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            tmp=path.with_suffix(path.suffix+'.download')
            with urllib.request.urlopen(url,timeout=180) as r,tmp.open('wb') as f:shutil.copyfileobj(r,f)
            tmp.replace(path)
        return path
    def booktext(name):
        p=data/name.replace('/','-');cached=SCALE/'data'/p.name
        if not p.exists() and cached.exists():shutil.copyfile(cached,p)
        download('https://storage.googleapis.com/deepmind-gutenberg/'+name,p);return p,p.read_bytes().decode('utf-8')
    # Original books packing is deliberately unchanged, including EOS boundaries.
    ids=[];target=(LARGE_BLOCKS+1)*BLOCK
    for name in sorted((ASSETS/'data/train-files.txt').read_text().splitlines()):
        p,text=booktext(name);encoded=tok.encode(text).ids;ids.extend(encoded);ids.append(eos);h=canonical(text);seen.add(h);book_fingerprints.append(shingles(text));book_sources.append({'source':name,'text_sha256':sha(p),'canonical_sha256':h,'tokens':len(encoded)});assets[str(p)]=sha(p)
        print('BOOK_TRAIN',name,len(ids),target,flush=True)
        if len(ids)>=target:break
    assert len(ids)>=target;pool=data/'books.bin';np.asarray(ids[:target],dtype='<i8').tofile(pool);del ids;assets[str(pool)]=sha(pool)
    original=Path(scale['train_path']);prefixbytes=original.stat().st_size
    with pool.open('rb') as f:prefixhash=hashlib.sha256(f.read(prefixbytes)).hexdigest()
    assert prefixhash==sha(original),'Short book data must reproduce the original recipe exactly';assets[str(original)]=sha(original)
    books={'dev':[],'test':[]};used_test={b['file'] for b in old['books']['test']}|{b['source'] for b in fac['books']}|{b['source'] for b in scale['books']['test']}|{b['source'] for b in transfer['pg19']};used_dev={b['file'] for b in old['books']['validation']}|{b['source'] for b in scale['books']['dev']}
    used_hash={b['sha256'] for b in old['books']['test']}|{b['text_sha256'] for b in fac['books']}|{b['text_sha256'] for b in scale['books']['test']}|{b['text_sha256'] for b in transfer['pg19']}
    def record(phase,domain,text,source,n,known=None):
        h=canonical(text)
        if h in seen:return False
        fp=known if known is not None else shingles(text)
        if any(overlap(fp,x) for x in heldout+book_fingerprints):excluded.append({'source':source,'reason':'near_duplicate','canonical_sha256':h});return False
        encoded=tok.encode(text).ids
        if len(encoded)<n+1:return False
        key=f'{domain}{sum(b["domain"]==domain for b in books[phase]):02d}';p=data/f'{phase}-{key}.npy';np.save(p,np.asarray(encoded[:n+1],dtype='<i8'));assets[str(p)]=sha(p);seen.add(h);heldout.append(fp)
        books[phase].append({'key':key,'domain':domain,'source':source,'canonical_sha256':h,'text_sha256':hashlib.sha256(text.encode()).hexdigest(),'path':str(p),'token_sha256':sha(p),'predictions':n,'full_tokens':len(encoded)});print('HELDOUT',phase,domain,key,flush=True);return True
    for phase,split,count,used in [('dev','validation',4,used_dev),('test','test',12,used_test)]:
        for name in sorted((ASSETS/'data'/f'{split}-files.txt').read_text().splitlines()):
            if name in used:continue
            p,text=booktext(name)
            if sha(p) in used_hash:continue
            if record(phase,'books',text,name,16384):assets[str(p)]=sha(p)
            if len(books[phase])==count:break
        assert len(books[phase])==count
    archive=TRANSFER/'data/longbench-data.zip';assets[str(archive)]=sha(archive)
    with zipfile.ZipFile(archive) as z:
        name=next(n for n in z.namelist() if n.endswith('qasper.jsonl'));unique={canonical(x['context']):x['context'] for x in map(json.loads,z.read(name).decode().splitlines())}
    old_science={b['source']['canonical_context_sha256'] for b in transfer['scientific']}
    for h in old_science:
        assert h in unique;seen.add(h);heldout.append(shingles(unique[h]))
    for h,text in sorted(unique.items()):
        if h in old_science:continue
        phase='dev' if sum(b['domain']=='science' for b in books['dev'])<4 else 'test'
        record(phase,'science',text,{'dataset':PINS['science_eval'],'canonical_sha256':h},2040)
        if sum(b['domain']=='science' for b in books['test'])==12:break
    assert sum(b['domain']=='science' for b in books['dev'])==4 and sum(b['domain']=='science' for b in books['test'])==12
    c4=PINS['general'];urls=set()
    def c4rows(split,shard):
        total='01024' if split=='train' else '00008';path=f'en/c4-{split}.{shard:05d}-of-{total}.json.gz';url=f'https://huggingface.co/datasets/{c4["repo"]}/resolve/{c4["revision"]}/{path}'
        with urllib.request.urlopen(url,timeout=180) as response,gzip.GzipFile(fileobj=response) as gz:
            for index,line in enumerate(gz):
                row=json.loads(line);yield {'text':row['text'],'url':row['url'],'source':{'repo':c4['repo'],'revision':c4['revision'],'path':path,'record':index,'url':row['url']}}
    for phase,shard,count in [('dev',0,4),('test',1,12)]:
        for row in c4rows('validation',shard):
            if row['url'] in urls:continue
            if record(phase,'general',row['text'],row['source'],2040):urls.add(row['url'])
            if sum(b['domain']=='general' for b in books[phase])==count:break
        assert sum(b['domain']=='general' for b in books[phase])==count
    # Training pools exclude every heldout and previously inspected scientific paper.
    def make_pool(domain,rows):
        ids=[];meta=[];needed=(2731+1)*BLOCK;rawpath=data/f'{domain}-consumed.jsonl'
        with rawpath.open('w') as f:
            for row in rows:
                text=row['text'];h=canonical(text)
                if h in seen or row.get('url') in urls:continue
                fp=shingles(text)
                if any(overlap(fp,x) for x in heldout):excluded.append({'source':row['source'],'canonical_sha256':h,'reason':'heldout_near_duplicate'});continue
                encoded=tok.encode(text).ids;seen.add(h);ids.extend(encoded);ids.append(eos);meta.append({'source':row['source'],'canonical_sha256':h,'tokens':len(encoded)});f.write(json.dumps(row)+'\n')
                if len(meta)%100==0:print('DOMAIN_TRAIN',domain,len(meta),len(ids),needed,flush=True)
                if len(ids)>=needed:break
        assert len(ids)>=needed,(domain,len(ids),needed);p=data/f'{domain}.bin';np.asarray(ids[:needed],dtype='<i8').tofile(p);assets[str(p)]=sha(p);assets[str(rawpath)]=sha(rawpath);return p,meta
    general,general_meta=make_pool('general',c4rows('train',0))
    pin=PINS['science_train'];parquet=download(f'https://huggingface.co/datasets/{pin["repo"]}/resolve/{pin["revision"]}/{pin["file"]}',data/'arxiv-train-00000.parquet');assets[str(parquet)]=sha(parquet)
    def science_rows():
        index=0
        for batch in pq.ParquetFile(parquet).iter_batches(batch_size=64,columns=['article']):
            for text in batch.column(0).to_pylist():
                if isinstance(text,str) and text.strip():yield {'text':text,'source':{**pin,'record':index}}
                index+=1
    science,science_meta=make_pool('science',science_rows());pools=[pool,general,science];mapped=[np.memmap(p,dtype='<i8',mode='r') for p in pools];case_data=[]
    for case in cases():
        desired=desired_order(case);orderpath=data/f'{case["label"]}-desired.npy';np.save(orderpath,desired);assets[str(orderpath)]=sha(orderpath)
        if case['condition']=='books' and case['steps']==1024:path=pool
        else:
            path=data/f'{case["label"]}.bin';out=np.memmap(path,dtype='<i8',mode='w+',shape=((case['blocks']+1)*BLOCK,));out[:BLOCK]=mapped[0][:BLOCK]
            actual=np.random.RandomState(case['seed']).permutation(np.arange(1,case['blocks']+1))
            for dst,(domain,block) in zip(actual,desired):out[dst*BLOCK:(dst+1)*BLOCK]=mapped[domain][block*BLOCK:(block+1)*BLOCK]
            out.flush();del out;assets[str(path)]=sha(path)
        case_data.append({'case':case,'train_path':str(path),'desired_order_path':str(orderpath),'desired_order_sha256':sha(orderpath),'domain_blocks':np.bincount(desired[:,0],minlength=3).tolist()})
    refs={}
    for seed in SEEDS:
        p=SCALE/'training'/f'joint-v1e-3-{seed}'/'final.pt';assets[str(p)]=sha(p);refs[str(seed)]={'path':str(p),'sha256':sha(p)}
    write(root/'prepared.json',{'assets':assets,'design_sha256':sha(root/'design.json'),'initial_sha256':sha(root/'initial.pt'),'model':old['models']['pythia410'],'cases':case_data,'books':books,'domain_pools':list(map(str,pools)),'training_sources':{'books':book_sources,'general':general_meta,'science':science_meta},'pins':PINS,'short_book_prefix_sha256':prefixhash,'short_book_reproduction_references':refs,'excluded_documents':excluded,'test_sealed_until_development_review':True,'objective':'unchanged full-block CE/noaux; EOS packed within-domain; four full raw KV slots; frozen backbone','cross_split_guard':'canonical text SHA + minimum256shared normalized-word5grams and >=.30 shorter-document containment; no loss selection','source_stream_note':'C4 pinned gzip streams stop after sufficient accepted data; consumed raw records and token buffers hashed; full compressed shard not downloaded or falsely claimed fully hashed'})
    print('DATA_FROZEN',len(assets),len(books['dev']),len(books['test']),flush=True)
    verify_sources(root)

if __name__=='__main__':
    import argparse,os
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();assert os.environ.get('SLURM_JOB_ID');prepare(a.root)
