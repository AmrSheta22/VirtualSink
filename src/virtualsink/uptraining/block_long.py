"""Resumable LSTM-protocol uptraining for explicit eviction-block memories."""
import argparse
import hashlib
import json
import math
import os
import signal
import time
from pathlib import Path

import torch

from .block_memory import BlockLayerState, BlockMemoryLM, BlockState
from .data import sha256
from .native import load_native
from .recurrent_data import TokenDocuments
from .train_recurrent import load_checkpoint, token_losses, unroll_loss

COMMON = dict(seed=1729, steps=2048, memory_warmup=128, lr_warmup=64,
    capacity=128, block_size=128, segment=256, unroll_segments=2, loss_chunk=8,
    base_lr=1e-5, memory_lr=3e-4, memory_bias=-4., null_bias=-8.,
    save_every=64, eval_every=256, validation_tokens=2048)
ARMS = ('block', 'null', 'fifo')


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def flags_for(arm):
    if arm not in ARMS:
        raise ValueError('invalid arm')
    return {} if arm == 'block' else dict(read_memory=False, read_null=arm == 'null')


def backbone_digest(model):
    digest = hashlib.sha256()
    for name, parameter in model.base.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def make_optimizer(model, arm, adapting, previous=None, cfg=None):
    cfg = COMMON if cfg is None else cfg
    flags_for(arm)
    groups = model.parameter_groups('full' if adapting else 'memory', cfg['base_lr'], cfg['memory_lr'])
    for name, parameter in model.memory.named_parameters():
        parameter.requires_grad_(arm == 'block' or (arm == 'null' and name.endswith(('null_weight', 'null_bias'))))
    groups = [dict(group, params=[p for p in group['params'] if p.requires_grad]) for group in groups]
    groups = [group for group in groups if group['params']]
    if not groups:
        return None
    optimizer = torch.optim.AdamW(groups, foreach=False)
    if previous is not None:
        for group in optimizer.param_groups:
            for parameter in group['params']:
                if parameter in previous.state:
                    optimizer.state[parameter] = previous.state[parameter]
    return optimizer


def set_rates(optimizer, step, cfg=None):
    cfg = COMMON if cfg is None else cfg
    if optimizer is None:
        return
    for group in optimizer.param_groups:
        base = group['weight_decay'] > 0
        start = cfg['memory_warmup'] if base else 0
        progress = max(0, step - start)
        warm = min(1., (progress + 1) / cfg['lr_warmup'])
        decay = .1 + .9 * .5 * (1 + math.cos(math.pi * progress / (cfg['steps'] - start)))
        group['lr'] = (cfg['base_lr'] if base else cfg['memory_lr']) * warm * decay


def train_pair(model, data, cursor, states, arm, device, cfg=None, perform_backward=True):
    """Two separately carried ordinary trajectories, matching the LSTM CE passes."""
    cfg = COMMON if cfg is None else cfg
    losses, next_states, expected_count, expected_cursor = [], [], None, None
    for state in states:
        loss, count, state, end = unroll_loss(model, data, cursor, state,
            cfg['segment'], cfg['unroll_segments'], flags_for(arm), device, cfg['loss_chunk'])
        if not count:
            raise ValueError('corpus exhausted before requested budget')
        if expected_count is not None and (count != expected_count or end != expected_cursor):
            raise AssertionError('ordinary trajectories have different data cursors')
        expected_count, expected_cursor = count, end
        mean = loss / count
        if not torch.isfinite(mean):
            raise FloatingPointError('nonfinite training CE')
        if perform_backward:
            mean.backward()
        losses.append(mean.item())
        next_states.append(None if state is None else state.detach())
        del loss, mean, state
    return losses, expected_count, tuple(next_states), expected_cursor


def pack_state(state):
    if state is None:
        return None
    return dict(position=state.position, capacity=state.capacity, block_size=state.block_size,
                layers=[[x.detach().cpu() for x in layer.tensors()] for layer in state.layers])


def unpack_state(saved, device):
    if saved is None:
        return None
    return BlockState(tuple(BlockLayerState(*(x.to(device) for x in layer)) for layer in saved['layers']),
                      saved['position'], saved['capacity'], saved['block_size'])


def save(path, model, optimizer, step, cursor, states, tokens, adapting, identity, best, digest):
    temporary = path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(), optimizer=None if optimizer is None else optimizer.state_dict(),
        step=step, cursor=cursor, states=[pack_state(state) for state in states], input_tokens=tokens,
        adapting=adapting, identity=identity, best=best, backbone_digest=digest,
        rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), temporary)
    temporary.replace(path)


@torch.no_grad()
def validate(model, data, arm, limit=2048, segment=256):
    training = model.training
    model.eval()
    ids = [i for i in range(len(data)) if data.length(i) > 4096]
    if not ids:
        raise ValueError('no long validation article')
    document, state = ids[0], None
    totals = {name: [0., 0] for name in ('all', 'post_eviction', 'post_publication')}
    mass, mass_count = None, 0
    try:
        for start in range(0, min(limit, data.length(document) - 1), segment):
            inputs, targets = data.segment(document, start, min(segment, limit - start))
            result = model(inputs.to(next(model.parameters()).device), state, diagnostics=True, **flags_for(arm))
            state = result.state
            losses = token_losses(model, result.hidden, targets.to(result.hidden.device), 8).double()
            positions = torch.arange(start, start + inputs.shape[1], device=losses.device)
            for name, boundary in (('all', 0), ('post_eviction', model.capacity),
                                   ('post_publication', model.capacity + model.block_size - 1)):
                selected = losses[positions >= boundary]
                totals[name][0] += selected.sum().item()
                totals[name][1] += selected.numel()
            summed = result.diagnostics.sum((0, 1, 2, 3))
            mass = summed if mass is None else mass + summed
            mass_count += result.diagnostics[..., 0].numel()
        report = {name: dict(tokens=n, ce=loss / n if n else None) for name, (loss, n) in totals.items()}
        report.update(document=document, mean_role_mass=(mass / mass_count).cpu().tolist())
        return report
    finally:
        model.train(training)


def build_model(manifest, cfg, device):
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    model = BlockMemoryLM(load_native(manifest['model_path']), cfg['capacity'], cfg['block_size']).to(device)
    with torch.no_grad():
        for bank in model.memory:
            bank.role_bias.fill_(cfg['memory_bias'])
            bank.null_bias.fill_(cfg['null_bias'])
    model.checkpointing = True
    return model


def verify_files(root):
    plan = json.loads((root / 'plan.json').read_text())
    for name, digest in plan['source_sha256'].items():
        if sha256(root / 'release' / name) != digest:
            raise ValueError('frozen source changed: ' + name)
    data_dir = Path(plan['data'])
    if sha256(data_dir / 'manifest.json') != plan['data_manifest_sha256']:
        raise ValueError('corpus manifest changed')
    manifest = json.loads((data_dir / 'manifest.json').read_text())
    for name, digest in manifest['pretrained_sha256'].items():
        if sha256(Path(manifest['model_path']) / name) != digest:
            raise ValueError('pretrained file changed: ' + name)
    return plan, manifest, data_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--max-hours', type=float, default=160.)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('requires Slurm GPU allocation')
    if not math.isfinite(args.max_hours) or args.max_hours <= 0:
        raise ValueError('max-hours must be positive and finite')
    plan, manifest, data_dir = verify_files(args.root)
    if plan['common'] != COMMON:
        raise ValueError('training configuration mismatch')
    gate = json.loads((args.root / 'gate.json').read_text())
    if gate['status'] != 'passed':
        raise RuntimeError('full-size GPU gate required')
    run = args.root / 'runs' / args.arm
    run.mkdir(parents=True, exist_ok=True)
    if (run / 'complete.json').exists():
        print('ALREADY_COMPLETE', flush=True)
        return
    identity = dict(arm=args.arm, common=COMMON, data_sha256=plan['data_manifest_sha256'],
                    sources=plan['source_sha256'])
    def emit(event, **values):
        row = dict(event=event, **values)
        print(json.dumps(row), flush=True)
        with (run / 'metrics.jsonl').open('a') as output:
            output.write(json.dumps(row) + '\n')
    model = build_model(manifest, COMMON, 'cuda')
    data = {split: TokenDocuments(data_dir, split, model.base.config.vocab_size) for split in ('train', 'validation')}
    step, tokens, cursor, states, adapting, best = 0, 0, (0, 0), (None, None), False, math.inf
    if (run / 'last.pt').exists():
        saved = load_checkpoint(run / 'last.pt')
        if saved['identity'] != identity:
            raise ValueError('resume identity mismatch')
        model.load_state_dict(saved['model'])
        step, tokens, cursor = saved['step'], saved['input_tokens'], tuple(saved['cursor'])
        states = tuple(unpack_state(state, 'cuda') for state in saved['states'])
        adapting, best, digest = saved['adapting'], saved['best'], saved['backbone_digest']
        optimizer = make_optimizer(model, args.arm, adapting)
        if optimizer is not None:
            optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        del saved
    else:
        digest = backbone_digest(model)
        optimizer = make_optimizer(model, args.arm, False)
        initial = validate(model, data['validation'], args.arm, limit=1024)
        atomic_json(run / 'initial.json', initial)
    atomic_json(run / 'config.json', identity)
    stopping = [False]
    def stop(*unused):
        stopping[0] = True
    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)
    started = time.monotonic()
    emit('startup', arm=args.arm, step=step, job=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name())
    while step < COMMON['steps'] and not stopping[0] and time.monotonic() - started < args.max_hours * 3600:
        if step == COMMON['memory_warmup'] and not adapting:
            if backbone_digest(model) != digest:
                raise AssertionError('backbone changed during frozen warmup')
            optimizer = make_optimizer(model, args.arm, True, optimizer)
            adapting = True
            atomic_json(run / 'transfer.json', dict(step=step, backbone_unchanged=True))
        model.train()
        tick = time.monotonic()
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        set_rates(optimizer, step)
        with torch.set_grad_enabled(optimizer is not None):
            losses, n, states, cursor = train_pair(model, data['train'], cursor, states, args.arm, 'cuda',
                                                  perform_backward=optimizer is not None)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True) if optimizer else torch.tensor(0.)
        if optimizer is not None:
            optimizer.step()
        step, tokens = step + 1, tokens + n
        torch.cuda.synchronize()
        emit('train', arm=args.arm, step=step, ce=losses[0], second_ce=losses[1], input_tokens=tokens,
             cursor=cursor, context_position=None if states[0] is None else states[0].position,
             step_seconds=time.monotonic() - tick, gradient_norm=norm.item(),
             peak_reserved_bytes=torch.cuda.max_memory_reserved())
        if step % COMMON['eval_every'] == 0 or step == COMMON['steps']:
            report = validate(model, data['validation'], args.arm, COMMON['validation_tokens'])
            atomic_json(run / f'validation-{step:04d}.json', report)
            emit('validation', step=step, **report)
            if report['post_eviction']['ce'] < best:
                best = report['post_eviction']['ce']
                temporary = run / 'best.tmp'
                torch.save(dict(model=model.state_dict(), step=step, identity=identity), temporary)
                temporary.replace(run / 'best.pt')
        if step % COMMON['save_every'] == 0:
            save(run / 'last.pt', model, optimizer, step, cursor, states, tokens, adapting, identity, best, digest)
    save(run / 'last.pt', model, optimizer, step, cursor, states, tokens, adapting, identity, best, digest)
    status = 'complete' if step == COMMON['steps'] else 'paused'
    if status == 'complete' and (tokens != plan['expected_budget']['input_tokens'] or list(cursor) != plan['expected_budget']['cursor']):
        raise AssertionError('completed training budget/cursor mismatch')
    atomic_json(run / (status + '.json'), dict(status=status, step=step, input_tokens=tokens,
        cursor=cursor, best_validation_ce=best, seconds=time.monotonic() - started))
    emit(status, step=step, input_tokens=tokens)


if __name__ == '__main__':
    main()
