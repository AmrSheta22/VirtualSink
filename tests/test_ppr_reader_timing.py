"""Layer-boundary regression and independent frozen-upper comparison."""
import importlib.util
from pathlib import Path
import sys

import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'hpc'))
from ppr_bibalex_port import legacy_math
legacy_math()
from transformers import Qwen2Config,Qwen2ForCausalLM
from ppr_hf_reference import HFDecoder
from ppr_sparse_reader import ReaderState,install_reader
from ppr_reader_timing import ScheduleGuard


def tiny():
    torch.manual_seed(41)
    cfg=Qwen2Config(vocab_size=48,hidden_size=16,intermediate_size=32,num_hidden_layers=24,
        num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=128,rope_theta=10000.,
        use_sliding_window=False,sliding_window=None,attention_dropout=0.)
    cfg._attn_implementation='eager'
    return Qwen2ForCausalLM(cfg).float().eval().requires_grad_(False)


@pytest.mark.parametrize('first,last',((8,16),(16,24)))
def test_exact_eight_layers_all_phases_and_fixed_sinks(first,last):
    model=tiny();pairs=[(torch.randn(1,1,4,8),torch.randn(1,1,4,8)) for _ in range(24)]
    copies=[tuple(t.clone() for t in p) for p in pairs]
    state=ReaderState(window=8,block=4,first_layer=first,last_layer=last,question_start=24)
    install_reader(model,pairs,state);guard=ScheduleGuard(model,state)
    try:
        state.reset('local',24,(),());state.phase='context';base=HFDecoder(model);base.run(list(range(1,25)))
        assert not state.traces and not any(guard.remote_tokens['context'].values())
        state.reset('oracle',24,(0,2),(1,9));decoder=base.fork();decoder.run([25,26,27],True)
        state.phase='candidate';decoder.fork().run([28],True)
        state.phase='generation';decoder.fork().run([29],True)
        proof=guard.finish(24,3,1,2)
        assert proof['active_layers']==list(range(first,last))
        assert proof['total_remote_block_reads']==16*(3+1+1)
        assert all(not t['selections'] for t in state.traces if not first<=t['layer']<last)
        assert {t['layer'] for t in state.traces if t['selections']}==set(range(first,last))
        for a,b in zip(pairs,copies):
            for x,y in zip(a,b):assert torch.equal(x,y)
    finally:guard.close()


def test_default_upper_logits_and_context_are_identical_to_frozen_reader():
    path=ROOT.parent/'upper-reader.py'
    if not path.exists():path=ROOT/'artifacts/ppr-reader-competence-20261111-bibalex-r1/node-results/study/release/hpc/ppr_sparse_reader.py'
    spec=importlib.util.spec_from_file_location('_ppr_frozen_upper_test',path);old=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=old;spec.loader.exec_module(old)
    model=tiny();pairs=[(torch.randn(1,1,4,8),torch.randn(1,1,4,8)) for _ in range(24)]
    outputs=[];caches=[]
    for module in (old,sys.modules['ppr_sparse_reader']):
        state=module.ReaderState(window=8,block=4,question_start=24)
        module.install_reader(model,pairs,state);state.phase='context';decoder=HFDecoder(model)
        decoder.run(list(range(1,25)));caches.append([t.clone() for t in decoder.cache.key_cache])
        state.reset('oracle',24,(0,2),(1,9));outputs.append(decoder.run([25,26,27],True))
    torch.testing.assert_close(outputs[0],outputs[1],atol=0,rtol=0)
    for a,b in zip(*caches):assert torch.equal(a,b)


def test_wrong_schedule_remote_reads_are_rejected():
    from types import SimpleNamespace
    guard=object.__new__(ScheduleGuard);guard.state=SimpleNamespace(question_start=24,arm='oracle',first_layer=8,last_layer=16,phase='question')
    guard.reset();guard.layer=16
    with pytest.raises(ValueError,match='outside intended schedule'):guard.check(torch.tensor([24]),torch.zeros(1,2,1,2))
    guard.layer=8
    with pytest.raises(ValueError,match='outside intended schedule'):guard.check(torch.tensor([24]),None)
