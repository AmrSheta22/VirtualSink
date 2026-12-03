"""Reuse fixed training streams; seal fresh length-selected confirmation texts."""
import gzip,hashlib,json,shutil,urllib.request,zipfile
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from run_prefix_kv import ASSETS,sha,write
from prepare_kv_diversity import canonical,shingles,overlap,PINS


def prepare(root):
    design=json.loads((root/'design.json').read_text());parent=Path(design['data_parent']);weighted=Path(design['weighted_parent'])
    old=json.loads((parent/'prepared.json').read_text())
    for name,h in old['assets'].items():assert sha(name)==h,name
    expected=json.loads((weighted/'slots1/initializer.json').read_text())['sha256']
    shutil.copyfile(weighted/'slots1/initial.pt',root/'initial.pt');assert sha(root/'initial.pt')==expected
    source=next(p for p in old['assets'] if p.endswith('/tokenizer.json'))
    tokenizer=Tokenizer.from_file(source);data=root/'data';data.mkdir()
    used=set();used_sources=set();inventories=[]
    def visit(x):
        if isinstance(x,dict):
            for key,v in x.items():
                if key in ['canonical_sha256','canonical_context_sha256','text_sha256','sha256'] and isinstance(v,str):used.add(v)
                if key in ['source','file','url'] and isinstance(v,str):used_sources.add(v)
                visit(v)
        elif isinstance(x,list):
            for v in x:visit(v)
    base=parent.parent
    for pattern in ['*/prepared.json','*/data-manifest.json','*/manifest.json']:
        for p in sorted(base.glob(pattern)):
            try:obj=json.loads(p.read_text())
            except (ValueError,OSError):continue
            # Avoid arbitrary source code/instructions: only inventory heldout identities.
            if any(k in obj for k in ['books','pg19','scientific']):
                for k in ['books','pg19','scientific']:
                    if k in obj:visit(obj[k])
                inventories.append({'path':str(p),'sha256':sha(p)})
    original=json.loads((ASSETS/'manifest.json').read_text());visit(original.get('books',{}))
    train_fingerprints=[]
    original_data=Path('/cluster/users/alex116u1/data/pythia-kv-diversity-volume-20261109-v1/data')
    for row in old['training_sources']['books']:
        p=original_data/row['source'].replace('/','-');text=p.read_text();assert sha(p)==row['text_sha256']
        train_fingerprints.append(shingles(text));used.add(canonical(text))
    for domain in ['general','science']:
        p=original_data/f'{domain}-consumed.jsonl'
        for line in p.read_text().splitlines():
            row=json.loads(line);text=row['text'];used.add(canonical(text));used_sources.add(row.get('url',''));train_fingerprints.append(shingles(text))
    # Development is fixed from the prior study; confirmation alone is fresh.
    books={'dev':old['books']['dev'],'test':[]};accepted=[];excluded=[];assets=dict(old['assets'])
    def record(domain,text,source,n):
        h=canonical(text);text_hash=hashlib.sha256(text.encode()).hexdigest()
        if h in used or text_hash in used:return False
        ids=tokenizer.encode(text).ids
        if len(ids)<n+1:return False
        fp=shingles(text)
        if any(overlap(fp,x) for x in train_fingerprints+accepted):excluded.append({'source':source,'reason':'near-overlap'});return False
        key=f'{domain}{sum(b["domain"]==domain for b in books["test"]):02d}';p=data/(key+'.npy');np.save(p,np.asarray(ids[:n+1],dtype='<i8'))
        raw=data/(key+'.txt');raw.write_text(text)
        b={'key':key,'domain':domain,'source':source,'canonical_sha256':h,'text_sha256':text_hash,'path':str(p),'token_sha256':sha(p),'predictions':n,'full_tokens':len(ids)}
        books['test'].append(b);used.add(h);used.add(text_hash);accepted.append(fp);assets[str(p)]=sha(p);assets[str(raw)]=sha(raw)
        print('FRESH_CONFIRMATION',domain,key,source,flush=True);return True
    for name in sorted((ASSETS/'data/test-files.txt').read_text().splitlines()):
        if name in used_sources:continue
        with urllib.request.urlopen('https://storage.googleapis.com/deepmind-gutenberg/'+name,timeout=120) as response:text=response.read().decode('utf-8')
        record('books',text,name,8192)
        if sum(b['domain']=='books' for b in books['test'])==6:break
    archive=Path('/cluster/users/alex116u1/data/kv-transfer-data-20261108-v1/data/longbench-data.zip')
    with zipfile.ZipFile(archive) as z:
        name=next(n for n in z.namelist() if n.endswith('qasper.jsonl'))
        unique={canonical(row['context']):row['context'] for row in map(json.loads,z.read(name).decode().splitlines())}
    for h,text in sorted(unique.items()):
        record('science',text,{'dataset':PINS['science_eval'],'canonical_sha256':h},2040)
        if sum(b['domain']=='science' for b in books['test'])==6:break
    # An unused validation shard, pinned revision; reject already used URLs/text.
    pin=PINS['general'];path='en/c4-validation.00002-of-00008.json.gz'
    with urllib.request.urlopen(f'https://huggingface.co/datasets/{pin["repo"]}/resolve/{pin["revision"]}/{path}',timeout=180) as response,gzip.GzipFile(fileobj=response) as gz:
        for index,line in enumerate(gz):
            row=json.loads(line)
            if row['url'] in used_sources:continue
            if record('general',row['text'],{'repo':pin['repo'],'revision':pin['revision'],'path':path,'record':index,'url':row['url']},2040):used_sources.add(row['url'])
            if sum(b['domain']=='general' for b in books['test'])==6:break
    assert all(sum(b['domain']==d for b in books['test'])==6 for d in ['books','general','science'])
    streams={str(seed):next(row for row in old['cases'] if row['case']['label']==f'mixture-4096-{seed}') for seed in [1729,1730]}
    for row in streams.values():
        assert row['domain_blocks']==[2731,2731,2730]
        order=np.load(row['desired_order_path']);assert len(order)==8192 and len(set(map(tuple,order.tolist())))==8192
    write(root/'prepared.json',{'assets':assets,'model':old['model'],'streams':streams,'books':books,'initializer_sha256':expected,
        'heldout_inventory':inventories,'fresh_confirmation_count':18,'overlap_exclusions':excluded,
        'freshness_scope':'Unused in inventoried LM studies, no loss-based selection; canonical/SHA and >=256shared5grams plus .30containment guard against pinned training pools; no pretraining-unseen claim',
        'source_sha256':sha(root/'source-sha256.json'),'design_sha256':sha(root/'design.json')})
    print('PREPARED_SHARED_MIXTURE_AND_FRESH_TEST',flush=True)
