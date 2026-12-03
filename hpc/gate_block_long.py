"""Full512-token warmup/full-backbone/serialization gate on a K80."""
import argparse
import json
import os
import time
from pathlib import Path

import torch

from virtualsink.uptraining.block_long import (
    COMMON, atomic_json, backbone_digest, build_model, make_optimizer, save,
    set_rates, train_pair, unpack_state, verify_files,
)
from virtualsink.uptraining.recurrent_data import TokenDocuments
from virtualsink.uptraining.train_recurrent import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('requires Slurm GPU allocation')
    _, manifest, data_dir = verify_files(args.root)
    cfg = dict(COMMON, steps=3, memory_warmup=1)
    print('MODEL_LOADING', flush=True)
    model = build_model(manifest, cfg, 'cuda')
    data = TokenDocuments(data_dir, 'train', model.base.config.vocab_size)
    digest = backbone_digest(model)
    cursor, states, tokens = (0, 0), (None, None), 0
    optimizer = make_optimizer(model, 'block', False, cfg=cfg)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    measurements = []
    for step in range(2):
        if step == 1:
            assert backbone_digest(model) == digest
            optimizer = make_optimizer(model, 'block', True, optimizer, cfg)
        optimizer.zero_grad(set_to_none=True)
        set_rates(optimizer, step, cfg)
        tick = time.monotonic()
        losses, count, states, cursor = train_pair(model, data, cursor, states, 'block', 'cuda', cfg)
        for name, p in model.memory.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
        if step == 1:
            for layer in model.base.model.layers:
                assert layer.self_attn.q_proj.weight.grad.abs().sum() > 0
            assert model.base.model.embed_tokens.weight.grad.abs().sum() > 0
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        tokens += count
        torch.cuda.synchronize()
        row = dict(step=step + 1, phase='memory' if step == 0 else 'full', ce=losses,
            tokens=count, seconds=time.monotonic() - tick, gradient_norm=norm.item(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved())
        measurements.append(row)
        print(json.dumps(dict(event='gate_update', **row)), flush=True)
    assert backbone_digest(model) != digest
    checkpoint = args.root / 'gate-resume.pt'
    save(checkpoint, model, optimizer, 2, cursor, states, tokens, True, {'gate': True}, 4., digest)
    optimizer.zero_grad(set_to_none=True)
    optimizer.state.clear()
    torch.cuda.empty_cache()
    saved = load_checkpoint(checkpoint)
    assert saved['step'] == 2 and saved['input_tokens'] == tokens and tuple(saved['cursor']) == cursor
    # Reload into the existing allocation; do not allocate a second full model.
    model.load_state_dict(saved['model'])
    optimizer.load_state_dict(saved['optimizer'])
    recovered = tuple(unpack_state(s, 'cuda') for s in saved['states'])
    for a, b in zip(states, recovered):
        if a is None:
            assert b is None
            continue
        assert a.position == b.position
        for left, right in zip(a.layers, b.layers):
            for x, y in zip(left.tensors(), right.tensors()):
                assert torch.equal(x, y)
    for name, parameter in model.state_dict().items():
        if isinstance(parameter, torch.Tensor):
            assert torch.equal(parameter.cpu(), saved['model'][name]), name
    for group in optimizer.param_groups:
        for p in group['params']:
            for name in ('exp_avg', 'exp_avg_sq'):
                assert torch.isfinite(optimizer.state[p][name]).all()
    report = dict(status='passed', job=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__), config=cfg, measurements=measurements,
        checkpoint_round_trip_exact=True, frozen_warmup_verified=True,
        backbone_updated_after_transfer=True, seconds=time.monotonic() - started,
        peak_reserved_bytes=torch.cuda.max_memory_reserved())
    atomic_json(args.root / 'gate.json', report)
    print('BLOCK_LONG_GPU_GATE_PASSED', flush=True)


if __name__ == '__main__':
    main()
