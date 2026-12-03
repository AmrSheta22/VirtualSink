"""Path/runtime adapter; imported scientific modules remain byte-identical."""
import os,runpy,sys
from pathlib import Path
import torch
root=Path(__file__).resolve().parent
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
torch.set_num_threads(4)
# Old checkpoints are trusted, pinned local artifacts with optimizer RNG state.
# Pin Torch1.12 below; no serialization reinterpretation is needed.
sys.path[:0]=[str(root/'release/hpc'),str(root/'release/src'),str(root/'upstream')]
import run_prefix_kv
run_prefix_kv.ASSETS=root/'runtime-assets'
if len(sys.argv)>2 and sys.argv[2] not in ['report','select']:
    print('GPU_RUNTIME',torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),flush=True)
script=sys.argv.pop(1)
runpy.run_path(str(root/'release/hpc'/script),run_name='__main__')
