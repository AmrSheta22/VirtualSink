"""Freeze shared data and isolated official Qwen reference dependencies."""
import argparse,hashlib,json,os,subprocess,sys,zipfile
from pathlib import Path
from run_prefix_kv import sha,write
from run_kv_factorial import verify_sources
DATA=Path('/cluster/users/alex116u1/data/kv-transfer-data-20261108-v1')
ASSETS=Path('/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3')

def main(root):
    assert os.environ.get('SLURM_JOB_ID');verify_sources(root)
    source=json.loads((DATA/'data-manifest.json').read_text())
    for p,h in source['assets'].items():assert sha(p)==h,p
    for name in ['streaming_llm/pos_shift/modify_gpt_neox.py','streaming_llm/kv_cache.py']:
        p=ASSETS/'upstream'/name;source['assets'][str(p)]=sha(p)
    write(root/'data-manifest.json',source);write(root/'data-origin.json',{'path':str(DATA),'manifest_sha256':sha(DATA/'data-manifest.json'),'preparer_source_manifest_sha256':sha(DATA/'source-sha256.json'),'changes':'Same frozen source/targets; additionally pin two oracle source files.'})
    with zipfile.ZipFile(DATA/'data/longbench-data.zip') as z:
        name=next(n for n in z.namelist() if n.endswith('/qasper.jsonl') or n=='qasper.jsonl');records=[json.loads(x) for x in z.read(name).decode().splitlines()]
    wanted={b['source']['canonical_context_sha256'] for b in source['scientific']};texts={}
    for r in records:
        text=' '.join(r['context'].split());h=hashlib.sha256(text.encode()).hexdigest()
        if h in wanted:texts[h]=text
    assert len(texts)==4;shingles={h:{tuple(t.lower().split()[i:i+5]) for i in range(len(t.split())-4)} for h,t in texts.items()};pairs=[];keys=sorted(shingles)
    for i,a in enumerate(keys):
        for b in keys[i+1:]:
            similarity=len(shingles[a]&shingles[b])/max(1,len(shingles[a]|shingles[b]));assert similarity<.8,'Potential same-document variants; stop before inference';pairs.append({'a':a,'b':b,'word5gram_jaccard':similarity})
    write(root/'scientific-deduplication.json',{'documents':4,'pairs':pairs,'policy':'CanonicalcontextSHA and near-identical-text guard; no labels/outcomes'})
    target=root/'hf-reference-dependencies'
    subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target',str(target),'transformers==4.40.2','tokenizers==0.19.1'],check=True)
    env=dict(os.environ);env['PYTHONPATH']=str(target)+os.pathsep+env['PYTHONPATH']
    probe="import json,torch,transformers,tokenizers;from transformers import Qwen2Config,Qwen2ForCausalLM;assert transformers.__version__=='4.40.2';assert torch.__version__.startswith('1.12.1');print(json.dumps({'torch':torch.__version__,'transformers':transformers.__version__,'tokenizers':tokenizers.__version__}))"
    output=subprocess.check_output([sys.executable,'-c',probe],env=env,text=True);write(root/'reference-import-check.json',json.loads(output))
    lock=subprocess.check_output([sys.executable,'-m','pip','freeze','--path',str(target)],text=True);(root/'reference-dependencies-lock.txt').write_text(lock)
    subprocess.run([sys.executable,'-m','pytest','-q','tests/test_qwen_full_kv.py','tests/test_kv_transfer_plan.py'],check=True)
    verify_sources(root);write(root/'bootstrap-complete.json',{'source_sha256':sha(root/'source-sha256.json'),'data_manifest_sha256':sha(root/'data-manifest.json'),'reference_lock_sha256':sha(root/'reference-dependencies-lock.txt'),'tests_passed':True})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(a.root)
