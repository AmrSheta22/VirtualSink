"""Freeze unused PG19 and deduplicated scientific contexts before any outcomes."""
import gzip,hashlib,io,json,urllib.request,zipfile
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from run_prefix_kv import ASSETS,sha,write
SCALE=Path('/cluster/users/alex116u1/data/pythia-kv-scale-20261106')
FACTORIAL=Path('/cluster/users/alex116u1/data/pythia-kv-factorial-20261104-streaming-followup')
QWEN=Path('/cluster/users/alex116u1/data/phase3-k80-20260909/hf-cache/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987')
LONG_REV='5e628be450b7e67fb7ae6e201bd6d8f7056f7672'


def download(url,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(url,timeout=180) as response:path.write_bytes(response.read())
    return path.read_bytes()

def prepare(root):
    data=root/'data';data.mkdir(exist_ok=True)
    old=json.loads((ASSETS/'manifest.json').read_text());scale=json.loads((SCALE/'prepared.json').read_text());fac=json.loads((FACTORIAL/'prepared.json').read_text())
    pm=Path(old['models']['pythia410']['path']);tokens={'pythia':Tokenizer.from_file(str(pm/'tokenizer.json')),'qwen':Tokenizer.from_file(str(QWEN/'tokenizer.json'))}
    assets={};models={}
    for label,p in [('pythia',pm),('qwen',QWEN)]:
        models[label]={'path':str(p),'assets':{str(x):sha(x) for x in p.iterdir() if x.name in ['model.safetensors','config.json','tokenizer.json']}}
        assets.update(models[label]['assets'])
    sources=[ASSETS/'manifest.json',SCALE/'prepared.json',FACTORIAL/'prepared.json',ASSETS/'data/test-files.txt',ASSETS/'data/train-files.txt',SCALE/'selection.json',SCALE/'initial.pt']
    for p in sources:assets[str(p)]=sha(p)
    excluded={b['file'] for b in old['books']['test']}|{b['source'] for b in fac['books']}|{b['source'] for b in scale['books']['test']}
    excluded_hashes={b['sha256'] for b in old['books']['test']}|{b['text_sha256'] for b in fac['books']}|{b['text_sha256'] for b in scale['books']['test']}
    documents=[]
    def record(key,domain,source,raw,encoded):
        paths={}
        for model,ids in encoded.items():
            p=data/f'{key}-{model}.npy';np.save(p,np.asarray(ids,dtype='<i8'));assets[str(p)]=sha(p);paths[model]={'path':str(p),'sha256':sha(p),'tokens':len(ids)}
        return {'key':key,'domain':domain,'source':source,'text_sha256':hashlib.sha256(raw).hexdigest(),'tokens':paths}
    for name in sorted((ASSETS/'data/test-files.txt').read_text().splitlines()):
        if name in excluded:continue
        p=data/name.replace('/','-');raw=download('https://storage.googleapis.com/deepmind-gutenberg/'+name,p);digest=sha(p)
        if digest in excluded_hashes:continue
        encoded={k:t.encode(raw.decode('utf-8')).ids for k,t in tokens.items()}
        if min(map(len,encoded.values()))<16385:continue
        assets[str(p)]=digest;documents.append(record(f'pg{len(documents):02d}','pg19',name,raw,{k:v[:16385] for k,v in encoded.items()}));print('NEW_PG19',len(documents),name,flush=True)
        if len(documents)==20:break
    assert len(documents)==20
    archive=data/'longbench-data.zip';download('https://huggingface.co/datasets/THUDM/LongBench/resolve/'+LONG_REV+'/data.zip',archive);assets[str(archive)]=sha(archive)
    with zipfile.ZipFile(archive) as z:
        name=next(n for n in z.namelist() if n.endswith('/qasper.jsonl') or n=='qasper.jsonl');records=[json.loads(line) for line in z.read(name).decode().splitlines()]
    unique={}
    for row in records:
        context=row['context'];canonical=' '.join(context.split());digest=hashlib.sha256(canonical.encode()).hexdigest()
        unique.setdefault(digest,context)
    scientific=[]
    for digest,context in sorted(unique.items()):
        encoded={k:t.encode(context).ids for k,t in tokens.items()}
        if min(map(len,encoded.values()))<2041:continue
        scientific.append(record(f'sci{len(scientific):02d}','scientific',{'dataset':'THUDM/LongBench','revision':LONG_REV,'subset':'qasper','canonical_context_sha256':digest},context.encode(),{k:v[:2041] for k,v in encoded.items()}))
        if len(scientific)==4:break
    assert len(scientific)==4
    # Training and development are separate from all new confirmation contexts.
    train=[];prefixes={'pythia':[],'qwen':[]};seen_books=0
    for name in sorted((ASSETS/'data/train-files.txt').read_text().splitlines()):
        p=data/name.replace('/','-');raw=download('https://storage.googleapis.com/deepmind-gutenberg/'+name,p);assets[str(p)]=sha(p);text=raw.decode()
        if seen_books<2:
            for label,t in tokens.items():prefixes[label].append(t.encode(text.lstrip()).ids[:4])
        seen_books+=1;ids=tokens['qwen'].encode(text).ids;train.extend(ids);train.append(tokens['qwen'].token_to_id('<|endoftext|>'))
        print('QWEN_TRAIN_TOKENS',len(train),flush=True)
        if len(train)>=4196352 and seen_books>=2:break
    assert len(train)>=4196352
    p=data/'qwen-train.bin';np.asarray(train[:4196352],dtype='<i8').tofile(p);assets[str(p)]=sha(p)
    dev=[]
    for i,b in enumerate(scale['books']['dev']):
        p=SCALE/'data'/b['source'].replace('/','-');assert sha(p)==b['text_sha256'];raw=p.read_bytes();encoded=tokens['qwen'].encode(raw.decode()).ids;assert len(encoded)>=16385
        dev.append(record(f'dev{i:02d}','pg19-dev',b['source'],raw,{'qwen':encoded[:16385]}));assets[str(p)]=sha(p)
    checkpoints={}
    for arm in ['values','joint']:
        for seed in [1729,1730,1731]:
            name=f'{arm}-v1e-3-{seed}';p=SCALE/'training'/name/'final.pt';summary=json.loads((p.parent/'summary.json').read_text());assert sha(p)==summary['final_sha256'];assets[str(p)]=sha(p)
            checkpoints[name]={'path':str(p),'sha256':sha(p),'qualification':json.loads((p.parent/'oracle.json').read_text())}
    write(root/'data-manifest.json',{'assets':assets,'models':models,'pg19':documents,'scientific':scientific,'qwen_dev':dev,'qwen_train_path':str(data/'qwen-train.bin'),'training_prefixes':prefixes,'qwen_original_prefix':train[:4],'pythia_checkpoints':checkpoints,'pythia_initial':str(SCALE/'initial.pt'),'pg19_excluded_sources':sorted(excluded),'selection_policy':'Length/source-only, frozen before inference; scientific context-only/no questions or answers; deduplicated canonical context; no loss selection','domain_amendment':'Before outcomes: WikiText previously broadly evaluated, so replace draft WikiText with fresh scientific Qasper contexts.'})
