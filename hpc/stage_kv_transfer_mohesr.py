"""Versioned, hash-checked relocation of the two frozen KV transfer studies.

No model inference on login nodes. Large files stream between SFTP servers,
never through a local checkpoint file. Existing releases are read-only.
"""
import hashlib,json,shlex,sys,time
from pathlib import Path
from bibalex_remote import connect as bib_connect
from deploy_mohesr_full512 import connect as once_connect,command

REPO=Path(__file__).resolve().parents[1]
OLD='/cluster/users/alex116u1/data/kv-transfer-20261108-v1'
ROOT='/nfs/slurm/alex005/VirtualSink/experiments/kv-transfer-20261109-mohesr-v1'
LOCAL=REPO/'artifacts/kv-transfer-20261109-mohesr-v1'

def connect(*args):
    for attempt in range(4):
        try:return once_connect(*args)
        except (TimeoutError,ConnectionError):
            if attempt==3:raise
            print('Network connection timed out; retrying after 20 seconds (no authentication rejection).',flush=True);time.sleep(20)

def relocated(p):return ROOT+'/imported'+p if p.startswith('/cluster/users/') else p
def rewrite(x):
    if isinstance(x,str):return relocated(x)
    if isinstance(x,list):return [rewrite(v) for v in x]
    if isinstance(x,dict):return {rewrite(k):rewrite(v) for k,v in x.items()}
    return x

def main():
    LOCAL.mkdir(parents=True,exist_ok=True)
    c=connect('hpclogin.mohesr.gov.eg','alex005','private_mohesr','known_hosts_mohesr',(REPO/'server_access/password_mohesr.txt').read_text().strip())
    c.get_transport().set_keepalive(15);b=bib_connect();b.get_transport().set_keepalive(15)
    try:
        command(c,f'mkdir -p {ROOT}/release {ROOT}/logs {ROOT}/pythia {ROOT}/qwen {ROOT}/runtime-assets {ROOT}/upstream')
        s=b.open_sftp();t=c.open_sftp()
        def mkdirs(path):
            try:t.stat(path);return
            except FileNotFoundError:pass
            mkdirs(path.rsplit('/',1)[0]);t.mkdir(path)
        def putbytes(path,raw):
            mkdirs(path.rsplit('/',1)[0])
            with t.open(path,'wb') as f:f.write(raw)
        def read(path):
            with s.open(path,'rb') as f:return f.read()
        source=json.loads(read(OLD+'/source-sha256.json'));manifest=json.loads(read(OLD+'/data-manifest.json'))
        # Transfer only the catalogued frozen source, not current workspace WIP.
        for name,digest in source.items():
            raw=read(OLD+'/release/'+name);assert hashlib.sha256(raw).hexdigest()==digest,name
            putbytes(ROOT+'/release/'+name,raw)
        putbytes(ROOT+'/source-sha256.json',json.dumps(source,indent=2).encode())
        for n in ['source-sha256.json','data-manifest.json','PROTOCOL.md','provenance.json','jobs.tsv']:
            raw=read(OLD+'/'+n);(LOCAL/('bibalex-'+n)).write_bytes(raw);putbytes(ROOT+'/bibalex-'+n,raw)
        assets=dict(manifest['assets'])
        for item in manifest['pythia_checkpoints'].values():assets[item['path']]=item['sha256']
        # Include all tokenizer/model sidecars and upstream package modules.
        for info in manifest['models'].values():
            for a in s.listdir_attr(info['path']):
                if a.filename.endswith(('.json','.txt','.safetensors')):
                    p=info['path']+'/'+a.filename
                    if p not in assets:assets[p]=hashlib.sha256(read(p)).hexdigest()
        up='/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3/upstream'
        def tree(folder):
            import stat
            for a in s.listdir_attr(folder):
                p=folder+'/'+a.filename
                if stat.S_ISDIR(a.st_mode) and a.filename not in ['.git','__pycache__']:yield from tree(p)
                elif a.filename.endswith('.py'):yield p
        for p in tree(up):
            raw=read(p);putbytes(ROOT+'/upstream/'+p[len(up)+1:],raw)
        # Safe resume: remote SHA check; an interrupted .partial is never accepted.
        for i,(p,digest) in enumerate(assets.items()):
            dst=relocated(p);size=s.stat(p).st_size
            _,o,_=c.exec_command('test -f '+shlex.quote(dst)+' && sha256sum '+shlex.quote(dst))
            result=o.read().decode();code=o.channel.recv_exit_status()
            if code==0 and result.split()[0]==digest:continue
            print('TRANSFER',i+1,len(assets),size,p,flush=True)
            mkdirs(dst.rsplit('/',1)[0])
            if p.endswith('/model.safetensors'):
                repo,rev=('EleutherAI/pythia-410m','9879c9b5f8bea9051dcb0e68dff21493d67e9d4f') if '/pythia410/' in p else ('Qwen/Qwen2.5-0.5B','060db6499f32faf8b98477b0a26969ef7d8b9987')
                command(c,'curl --silent --show-error --fail -L --retry 2 --connect-timeout 20 --max-time 600 '+shlex.quote('https://huggingface.co/'+repo+'/resolve/'+rev+'/model.safetensors')+' -o '+shlex.quote(dst+'.download')+' && echo '+digest+'  '+shlex.quote(dst+'.download')+' | sha256sum -c - && mv '+shlex.quote(dst+'.download')+' '+shlex.quote(dst))
                continue
            h=hashlib.sha256();last=time.monotonic();done=0
            with s.open(p,'rb') as src,t.open(dst+'.partial','wb') as dest:
                src.prefetch(size,max_concurrent_requests=16)
                dest.set_pipelined(True)
                while True:
                    raw=src.read(1024*1024)
                    if not raw:break
                    h.update(raw);dest.write(raw);done+=len(raw)
                    if time.monotonic()-last>25:print('TRANSFER_BYTES',done,size,flush=True);last=time.monotonic()
            assert h.hexdigest()==digest,p
            command(c,'echo '+digest+'  '+shlex.quote(dst+'.partial')+' | sha256sum -c - && mv '+shlex.quote(dst+'.partial')+' '+shlex.quote(dst))
        localmanifest=rewrite(manifest)
        localmanifest['assets'].update({relocated(p):h for p,h in assets.items()})
        putbytes(ROOT+'/data-manifest.json',json.dumps(localmanifest,indent=2).encode())
        original=json.loads(read('/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3/manifest.json'))
        putbytes(ROOT+'/runtime-assets/manifest.json',json.dumps(rewrite(original),indent=2).encode())
        migration={'from':OLD,'to':ROOT,'source_files_byte_identical':source,'path_mapping':'/cluster/users/... -> ROOT/imported/cluster/users/...','assets':assets,'hardware_change':'K80 to A100 MIG; repeat all numerical gates, no tolerance changes; timings only within new cluster','scientific_protocol_unchanged':True}
        putbytes(ROOT+'/migration.json',json.dumps(migration,indent=2).encode());(LOCAL/'migration.json').write_text(json.dumps(migration,indent=2))
        for n in ['mohesr_kv_entry.py','bootstrap_kv_mohesr.py']:
            putbytes(ROOT+'/'+n,(REPO/'hpc'/n).read_bytes().replace(b'\r\n',b'\n'))
        putbytes(ROOT+'/sitecustomize.py',(REPO/'hpc/kv_transfer_sitecustomize.py').read_bytes().replace(b'\r\n',b'\n'))
        adapters={n:hashlib.sha256((REPO/'hpc'/local).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n,local in [('sitecustomize.py','kv_transfer_sitecustomize.py'),('mohesr_kv_entry.py','mohesr_kv_entry.py'),('bootstrap_kv_mohesr.py','bootstrap_kv_mohesr.py')]}
        putbytes(ROOT+'/adapters-sha256.json',json.dumps(adapters,indent=2).encode())
        print('STAGED',ROOT,flush=True)
    finally:b.close();c.close()

if __name__=='__main__':main()

