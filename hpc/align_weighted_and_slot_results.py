"""Align existing results on exact target IDs; no inference or training."""
import hashlib,io,json,math,shlex,tarfile
from pathlib import Path
import numpy as np
import torch
from bibalex_remote import connect

REPO=Path(__file__).resolve().parents[1]
W=REPO/'artifacts/pythia-weighted-prefix-20261118-v1'
OUT=REPO/'artifacts/pythia-slot-initialization-alignment-20261119';OUT.mkdir(exist_ok=True)
REMOTE='/cluster/users/alex116u1/data/pythia-kv-slots-20261112-v3'


def sha(raw):return hashlib.sha256(raw).hexdigest()


def main():
    with tarfile.open(W/'evidence.tar.gz') as archive:
        data={f.name:archive.extractfile(f).read() for f in archive.getmembers() if f.isfile()}
    m=json.loads(data['prepared.json']);source=json.loads(data['source-sha256.json'])
    docs=[b for b in m['books']['test'] if b['domain'] in ['books','science']]
    requests=[dict(key=b['key'],predictions=b['predictions']) for b in docs]
    code='''import json,hashlib
from pathlib import Path
import numpy as np
r=Path(ROOT);requests=REQUESTS
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
m=json.loads((r/'prepared.json').read_text());source=json.loads((r/'source-sha256.json').read_text());out={'model':m['model'],'source':source,'docs':{}}
for request in requests:
 key=request['key'];n=request['predictions'];book=next(b for b in m['books']['test'] if b['key']==key)
 assert sha(book['path'])==book['token_sha256'];tokens=np.load(book['path'])[:n+1]
 row={'token_prefix_sha256':hashlib.sha256(tokens.astype('<i8').tobytes()).hexdigest(),'domain':book['domain'],'predictions':n,'policies':{}}
 for policy in ['natural','frozen1','frozen4','s1-1729','s1-1730','s4-1729','s4-1730']:
  p=r/'results/test'/policy/key;c=json.loads((p/'complete.json').read_text());i=json.loads((p/'identity.json').read_text());v=np.load(p/'losses.npy')
  assert sha(p/'losses.npy')==c['loss_sha256'] and np.isfinite(v).all() and abs(v.mean()-c['ce'])<1e-10
  assert i['book']==book and i['source_sha256']==sha(r/'source-sha256.json') and i['prepared_sha256']==sha(r/'prepared.json')
  row['policies'][policy]={'all_ce':float(v[:n].mean()),'post_ce':float(v[1024:n].mean()),'full_loss_sha256':c['loss_sha256']}
 out['docs'][key]=row
print(json.dumps(out))
'''.replace('Path(ROOT)',f'Path({REMOTE!r})').replace('REQUESTS',repr(requests))
    c=connect()
    try:
        _,o,e=c.exec_command('/cluster/users/alex116u1/data/phase3-k80-20260909/environment/bin/python -c '+shlex.quote(code));raw=o.read().decode();error=e.read().decode();assert o.channel.recv_exit_status()==0,error
        old=json.loads(raw);(OUT/'matched-slot-cells.json').write_text(json.dumps(old,indent=2))
        with c.open_sftp() as s:
            for slots in [1,4]:s.get(REMOTE+f'/slots{slots}/initial.pt',str(OUT/f'original-slots{slots}-initial.pt'))
    finally:c.close()
    assert old['model']==m['model']
    same={name:old['source'][name]==source[name] for name in ['src/virtualsink/uptraining/prefix_kv.py','src/virtualsink/uptraining/neox_streaming.py','hpc/run_kv_scale.py']}
    assert all(same.values())
    new={}
    for book in docs:
        key=book['key'];tokens=np.load(io.BytesIO(data['data/'+Path(book['path']).name]))
        assert sha(tokens.astype('<i8').tobytes())==old['docs'][key]['token_prefix_sha256']
        new[key]={}
        for policy in ['natural','frozen1','frozen4','s1-1729','s1-1730','s4-1729','s4-1730']:
            p=f'results/{policy}/{key}';v=np.load(io.BytesIO(data[p+'/losses.npy']));complete=json.loads(data[p+'/complete.json'])
            assert sha(data[p+'/losses.npy'])==complete['loss_sha256'] and np.isfinite(v).all()
            new[key][policy]={'all_ce':float(v.mean()),'post_ce':float(v[1024:].mean())}
    def compare(a,b):
        delta=sum((x[k].double()-y[k].double()).square().sum().item() for x,y in zip(a,b) for k in ['key','value'])**.5
        norm=sum(x[k].double().square().sum().item() for x in a for k in ['key','value'])**.5
        return {'max_absolute_delta':max((x[k]-y[k]).abs().max().item() for x,y in zip(a,b) for k in ['key','value']),'relative_l2_delta':delta/norm}
    first=torch.load(OUT/'original-slots1-initial.pt',map_location='cpu',weights_only=True)
    weighted=torch.load(W/'slots1-initial.pt',map_location='cpu',weights_only=True)
    four=torch.load(W/'slots4-initial.pt',map_location='cpu',weights_only=True)
    uniform=[{k:v.double().mean(1,keepdim=True).to(v.dtype) for k,v in layer.items()} for layer in four]
    result={'same_model_and_exact_targets':True,'same_attention_decoder_optimizer_source':same,'initializer_comparisons':{'weighted_vs_original_first':compare(weighted,first),'weighted_vs_uniform_mean':compare(weighted,uniform)},'domains':{},'no_new_inference_or_training':True}
    for domain in ['books','science']:
        dd=[b for b in docs if b['domain']==domain];result['domains'][domain]={}
        for region in ['all','post']:
            rows={}
            for study,values in [('mixture_8M',old['docs']),('books_4M',new)]:
                def mean(policies):
                    return float(np.mean([(values[b['key']]['policies'] if study=='mixture_8M' else values[b['key']])[p][region+'_ce'] for b in dd for p in policies]))
                ce={name:mean(policies) for name,policies in [('natural',['natural']),('frozen1',['frozen1']),('frozen4',['frozen4']),('trained1',['s1-1729','s1-1730']),('trained4',['s4-1729','s4-1730'])]}
                rows[study]={'ce':ce,'ppl':{k:math.exp(v) for k,v in ce.items()},'trained1_vs_4_percent':100*math.expm1(ce['trained1']-ce['trained4']),
                    'frozen1_vs_4_percent':100*math.expm1(ce['frozen1']-ce['frozen4']),
                    'training1_percent':100*math.expm1(ce['trained1']-ce['frozen1']),'training4_percent':100*math.expm1(ce['trained4']-ce['frozen4'])}
            rows['weighted_frozen1_vs_first_frozen1_percent']=100*math.expm1(rows['books_4M']['ce']['frozen1']-rows['mixture_8M']['ce']['frozen1'])
            assert abs(rows['books_4M']['ce']['natural']-rows['mixture_8M']['ce']['natural'])<1e-10
            result['domains'][domain][region]=rows
    (OUT/'alignment.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
