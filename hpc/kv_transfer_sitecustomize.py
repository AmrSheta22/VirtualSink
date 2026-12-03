"""Relocate frozen Pythia loader in every fresh worker and oracle subprocess."""
from pathlib import Path
import torch
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
import run_prefix_kv
run_prefix_kv.ASSETS=Path(__file__).resolve().parent/'runtime-assets'
