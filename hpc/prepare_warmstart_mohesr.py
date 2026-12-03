"""Validate the exact Bibalex-captured prefix on MOHESR before case migration."""
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from run_value_diffusion import write,verify_source,gpu_setup,datasets
from run_diffusion_warmstart import load_case
from virtualsink.uptraining.data import sha256
from virtualsink.uptraining.native import load_native,set_window,set_diffusion
from virtualsink.uptraining.qwen import disable_sinks
from virtualsink.uptraining.frozen_window_sinks import FrozenSinkDecoder
from virtualsink.uptraining.frozen_prefix import install_frozen_prefix,prefix_digest


def main(root):
    plan=verify_source(root);gpu_setup(1729)
    original=json.loads((root/'canonical-identity.json').read_text())
    manifest=json.loads((Path(plan['data_dir'])/'manifest.json').read_text())
    assets={str(Path(plan['data_dir'])/'manifest.json'):sha256(Path(plan['data_dir'])/'manifest.json')}
    for entry in manifest['splits'].values():
        path=Path(plan['data_dir'])/entry['file']
        assert sha256(path)==entry['sha256'];assets[str(path)]=entry['sha256']
    for old,digest in original['assets'].items():
        if old.endswith('config.json') or old.endswith('.safetensors'):
            path=Path(manifest['model_path'])/Path(old).name
            assert sha256(path)==digest;assets[str(path)]=digest
    assert sha256(root/'frozen-prefix.pt')==original['prefix_file_sha256']
    pairs=[(k.cuda(),v.cuda()) for k,v in torch.load(root/'frozen-prefix.pt',map_location='cpu')]
    model=load_native(manifest['model_path'],plan['chunk_size']).cuda().eval()
    set_window(model,128);disable_sinks(model)
    data=datasets(plan,manifest);ids=data['train'][2].cuda()
    oracle=FrozenSinkDecoder(model,pairs)
    with torch.no_grad():
        expected=torch.cat([oracle.hidden(ids[i:i+32]) for i in range(0,len(ids),32)])
        install_frozen_prefix(model,pairs,128)
        assert prefix_digest(model)==original['prefix_tensor_sha256']
        actual=model.model(ids[None]).last_hidden_state[0]
        maximum=0.;ce_error=0.
        for start in range(0,len(ids)-1,32):
            end=min(start+32,len(ids)-1)
            a=model.lm_head(actual[start:end]);b=model.lm_head(expected[start:end])
            maximum=max(maximum,(a-b).abs().max().item())
            ca=F.cross_entropy(a,ids[start+1:end+1],reduction='none')
            cb=F.cross_entropy(b,ids[start+1:end+1],reduction='none')
            ce_error=max(ce_error,(ca-cb).abs().max().item())
            torch.testing.assert_close(a,b,atol=.003,rtol=.0001)
        assert ce_error<.003
        set_diffusion(model,2,.1,mix=0)
        mixed=model.model(ids[None]).last_hidden_state[0]
        assert torch.equal(mixed,actual)
    identity=dict(original,manifest=manifest,assets=assets,plan_sha256=sha256(root/'plan.json'),
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        gate=dict(passed=True,predictions=len(ids)-1,max_logit_error=maximum,max_ce_error=ce_error,
                  reference='existing FrozenSinkDecoder, canonical Bibalex prefix bytes'),
        warmstart_gate=dict(mix0_bitwise_equal=True,training_positions=len(ids)),
        canonical_identity_sha256=sha256(root/'canonical-identity.json'),
        migration='Same scientific cases, source kernels, model/data bytes and frozen prefix; paths/runtime/hardware differ')
    write(root/'identity.json',identity)
    print('MOHESR_CANONICAL_FROZEN_AND_MIX0_GATES_PASSED',maximum,ce_error,torch.cuda.get_device_name(),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]))
