"""Download pinned public safetensors on a Slurm CPU node; verify LFS hashes."""
import hashlib,json,os,shutil,sys,time,urllib.request
from pathlib import Path
from smol_mixture_plan import MODELS
from run_prefix_kv import sha,write
def main(root):
    assert os.environ.get('SLURM_JOB_ID');proof={}
    for size,(repo,rev) in MODELS.items():
        with urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true',timeout=120) as f:metadata=json.load(f)
        assert metadata['sha']==rev;folder=root/'models'/size;folder.mkdir(parents=True,exist_ok=True)
        for item in metadata['siblings']:
            name=item['rfilename']
            if '/' in name or not name.endswith(('.json','.safetensors')):continue
            path=folder/name
            for attempt in range(3):
                try:
                    if not path.exists():
                        with urllib.request.urlopen(f'https://huggingface.co/{repo}/resolve/{rev}/{name}',timeout=180) as response,path.with_suffix(path.suffix+'.download').open('wb') as out:shutil.copyfileobj(response,out,1024*1024)
                        path.with_suffix(path.suffix+'.download').replace(path)
                    assert path.stat().st_size==item['size']
                    if 'lfs' in item:assert sha(path)==item['lfs']['sha256']
                    else:assert hashlib.sha1(b'blob '+str(path.stat().st_size).encode()+b'\0'+path.read_bytes()).hexdigest()==item['blobId']
                    break
                except Exception:
                    if path.exists():path.rename(path.with_suffix(path.suffix+f'.failed-{attempt}'))
                    if attempt==2:raise
                    time.sleep(5)
            proof[str(path)]={'sha256':sha(path),'repo':repo,'revision':rev};print('PINNED_MODEL_FILE_VERIFIED',size,name,path.stat().st_size,flush=True)
    write(root/'model-downloads.json',proof)
if __name__=='__main__':main(Path(sys.argv[1]))
