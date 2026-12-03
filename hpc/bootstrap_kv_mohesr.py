"""CPU-only environment/source/assets qualification for relocated frozen jobs."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
assert os.environ.get('SLURM_JOB_ID')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
    return h.hexdigest()
for n,h in json.loads((root/'source-sha256.json').read_text()).items():assert sha(root/'release'/n)==h,n
for n,h in json.loads((root/'adapters-sha256.json').read_text()).items():assert sha(root/n)==h,n
for n,h in json.loads((root/'data-manifest.json').read_text())['assets'].items():assert sha(n)==h,n
import torch,transformers,tokenizers,numpy
assert torch.__version__.startswith('1.12.1')
assert transformers.__version__=='4.33.3'
subprocess.run([sys.executable,'-c',f"from run_prefix_kv import ASSETS;assert str(ASSETS)=={str(root/'runtime-assets')!r};print('FRESH_PROCESS_PATH_ADAPTER_PASSED')"],check=True)
subprocess.run([sys.executable,'-m','pytest','-q','tests/test_qwen_full_kv.py','tests/test_kv_transfer_plan.py'],cwd=root/'release',check=True)
env=dict(os.environ);env['PYTHONPATH']=str(root/'hf-reference-dependencies')+os.pathsep+env['PYTHONPATH']
subprocess.run([sys.executable,'-c',"import transformers,tokenizers;from transformers import Qwen2ForCausalLM;assert transformers.__version__=='4.40.2';assert tokenizers.__version__=='0.19.1'"],env=env,check=True)
result={'torch':torch.__version__,'transformers':transformers.__version__,'numpy':numpy.__version__,'tokenizers':tokenizers.__version__,'tests_passed':True,'assets_passed':True,'source_files_byte_identical':True,'python':sys.version}
(root/'bootstrap-complete.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
