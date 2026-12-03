"""Slurm-only frozen-KV block-router pilot, immutable plan and source identity."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F

from virtualsink.attention.temporal_ppr import RouterConfig
from virtualsink.uptraining.temporal_ppr import install_temporal_ppr
from virtualsink.uptraining.native import load_native, set_window
from virtualsink.uptraining.qwen import disable_sinks, parameter_groups
from virtualsink.uptraining.frozen_prefix import install_frozen_prefix, prefix_digest
from virtualsink.uptraining.frozen_window_sinks import capture_prefix, FrozenSinkDecoder
from virtualsink.uptraining.data import TokenBlocks, sha256
from virtualsink.uptraining.train import language_loss


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def setup(seed):
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('GPU execution requires a CUDA Slurm allocation')
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)


def verify(root):
    source = json.loads((root/'source-sha256.json').read_text())
    for name, digest in source.items():
        if sha256(root/'release'/name) != digest: raise ValueError('source changed: '+name)
    assets = json.loads((root/'assets-sha256.json').read_text())
    for name, digest in assets.items():
        if sha256(root/'assets'/name) != digest: raise ValueError('asset changed: '+name)
    return json.loads((root/'plan.json').read_text())


def data_sets(root, plan):
    c = json.loads((root/'assets/model/config.json').read_text())
    return {s: TokenBlocks(root/'assets/data'/f'{s}.bin', plan['seq_len'], c['vocab_size'])
            for s in ('train', 'validation', 'test')}


def prefix_pairs(root):
    return [(k.cuda(), v.cuda()) for k, v in torch.load(root/'frozen-prefix.pt', map_location='cpu')]


def configure(model, root, cfg):
    set_window(model, 132); disable_sinks(model)
    install_frozen_prefix(model, prefix_pairs(root), 132)
    return install_temporal_ppr(model, cfg)


def prepare(root, backend):
    plan = verify(root); setup(1729)
    model = load_native(root/'assets/model', plan['chunk_size']).cuda().eval()
    set_window(model, 132); disable_sinks(model)
    data = data_sets(root, plan)
    if (root/'frozen-prefix.pt').exists():
        pairs = prefix_pairs(root)
    else:
        prefix_ids = torch.tensor(data['train'].tokens[:4].astype(np.int64), device='cuda')
        pairs = capture_prefix(model, prefix_ids)
        torch.save([(k.cpu(), v.cpu()) for k, v in pairs], root/'frozen-prefix.pt')
    oracle = FrozenSinkDecoder(model, pairs)
    ids = data['train'][0].cuda()
    with torch.no_grad():
        expected = torch.cat([oracle.hidden(ids[i:i+32]) for i in range(0, len(ids), 32)])
        install_frozen_prefix(model, pairs, 132)
        install_temporal_ppr(model, RouterConfig(method='swa', backend=backend))
        actual = model.model(ids[None]).last_hidden_state[0]
        max_logit, max_ce = 0., 0.
        for start in range(0, len(ids)-1, 32):
            end = min(start+32, len(ids)-1)
            a, b = model.lm_head(actual[start:end]), model.lm_head(expected[start:end])
            max_logit = max(max_logit, (a-b).abs().max().item())
            ca = F.cross_entropy(a, ids[start+1:end+1], reduction='none')
            cb = F.cross_entropy(b, ids[start+1:end+1], reduction='none')
            max_ce = max(max_ce, (ca-cb).abs().max().item())
            torch.testing.assert_close(a, b, atol=.003, rtol=.0001)
        if max_ce >= .003: raise ValueError('frozen SWA CE parity failed')
    cfg = RouterConfig(backend=backend, steps=8)
    install_temporal_ppr(model, cfg)
    model.gradient_checkpointing_enable(); model.train()
    groups = parameter_groups(model, 'attention', plan['lr'], plan['lr'])
    digest = prefix_digest(model)
    loss, _ = language_loss(model, ids[None], plan['chunk_size'])
    loss.backward()
    gradient_checks = {}
    for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
        grad = getattr(model.model.layers[0].self_attn, name).weight.grad
        if grad is None or not torch.isfinite(grad).all() or not grad.abs().sum()>0:
            raise ValueError('missing/nonfinite projection gradient: '+name)
        gradient_checks[name] = grad.norm().item()
    if prefix_digest(model) != digest: raise ValueError('frozen prefix mutated')
    write(root/f'gate-{backend}.json', dict(passed=True, backend=backend, max_logit=max_logit,
        max_ce=max_ce, backward_lm_ce=loss.item(), gradient_norms=gradient_checks,
        prefix_tensor_sha256=digest, prefix_file_sha256=sha256(root/'frozen-prefix.pt'),
        prefix_source='first four TRAINING tokens, sequential capture on canonical MOHESR gate; exact file shared with Bibalex',
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
        plan_sha256=sha256(root/'plan.json'), source_sha256=sha256(root/'source-sha256.json')))
    print('GATE_PASSED', backend, max_logit, max_ce, gradient_checks, flush=True)


@torch.no_grad()
def evaluate(model, data, count, chunk):
    model.eval(); losses = []; masses = []
    for i in range(count):
        loss, gates = language_loss(model, data[i][None].cuda(), chunk)
        losses.append(loss.item())
        masses.append(torch.stack([g.mean() for g in gates]).mean().item())
    return dict(ce=statistics.mean(losses), ppl=math.exp(statistics.mean(losses)),
                per_block_ce=losses, mean_physical_mass=statistics.mean(masses))


def trial(root, index, backend, attempt):
    plan = verify(root); case = plan['cases'][index]
    gate = json.loads((root/f'gate-{backend}.json').read_text())
    if not gate['passed'] or gate['prefix_file_sha256'] != sha256(root/'frozen-prefix.pt'):
        raise ValueError('missing gate or changed prefix')
    folder = root/'results'/case['id']/f'attempt-{attempt}'
    folder.mkdir(parents=True, exist_ok=False)
    try:
        setup(case['seed'])
        cfg = RouterConfig(**case['router'], backend=backend)
        model = configure(load_native(root/'assets/model', plan['chunk_size']).cuda(), root, cfg)
        digest = prefix_digest(model)
        if digest != gate['prefix_tensor_sha256']: raise ValueError('prefix tensor identity mismatch')
        groups = parameter_groups(model, 'attention', plan['lr'], plan['lr'])
        opt = torch.optim.AdamW(groups, foreach=False)
        model.gradient_checkpointing_enable()
        data = data_sets(root, plan)
        order = plan['training_order'][str(case['seed'])]
        order_hash = hashlib.sha256(np.asarray(order, dtype='<i8').tobytes()).hexdigest()
        identity = dict(case=case, router=asdict(cfg), seed=case['seed'], backend=backend,
            gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
            job=os.environ['SLURM_JOB_ID'], node=os.uname().nodename,
            source_sha256=sha256(root/'source-sha256.json'), plan_sha256=sha256(root/'plan.json'),
            assets_sha256=sha256(root/'assets-sha256.json'), prefix_file_sha256=sha256(root/'frozen-prefix.pt'),
            prefix_tensor_sha256=digest, training_order_sha256=order_hash,
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        write(folder/'config.json', identity)
        print('TRIAL_START', case['id'], backend, flush=True)
        initial = evaluate(model, data['validation'], plan['validation_blocks'], plan['chunk_size'])
        torch.cuda.reset_peak_memory_stats(); times = []
        with (folder/'metrics.jsonl').open('w') as log:
            for step in range(plan['steps']):
                model.train(); opt.zero_grad(set_to_none=True)
                scale = min(1., (step+1)/4) * .5*(1+math.cos(math.pi*step/plan['steps']))
                for group in opt.param_groups: group['lr'] = plan['lr']*scale
                tokens = data['train'][order[step]][None].cuda()
                torch.cuda.synchronize(); began = time.monotonic()
                loss, _ = language_loss(model, tokens, plan['chunk_size'])
                if not torch.isfinite(loss): raise FloatingPointError('nonfinite LM loss')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step(); torch.cuda.synchronize(); seconds = time.monotonic()-began
                times.append(seconds)
                row = dict(step=step+1, ce=loss.item(), grad_norm=norm.item(), seconds=seconds,
                           lr=plan['lr']*scale)
                log.write(json.dumps(row)+'\n'); log.flush(); write(folder/'progress.json', row)
                if (step+1)%4 == 0: print('TRAIN', case['id'], step+1, row['ce'], seconds, flush=True)
        memory = dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
        final = evaluate(model, data['validation'], plan['validation_blocks'], plan['chunk_size'])
        test = evaluate(model, data['test'], plan['test_blocks'], plan['chunk_size'])
        if prefix_digest(model) != digest: raise ValueError('immutable KV changed during optimization')
        torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, folder/'adapter.pt')
        write(folder/'complete.json', dict(identity=identity, steps=plan['steps'],
            input_tokens=plan['steps']*plan['seq_len'], initial_validation=initial,
            final_validation=final, test=test, memory=memory, step_seconds=times,
            median_step_seconds=statistics.median(times[2:]),
            final_prefix_sha256=prefix_digest(model), metrics_sha256=sha256(folder/'metrics.jsonl'),
            adapter_sha256=sha256(folder/'adapter.pt'), config_sha256=sha256(folder/'config.json')))
        print('TRIAL_COMPLETE', case['id'], test['ce'], flush=True)
    except BaseException as exc:
        write(folder/'FAILED.json', dict(type=type(exc).__name__, message=str(exc), case=case))
        raise


def report(root, backend):
    plan = verify(root); results = []; missing = []
    for case in plan['cases']:
        completed = sorted((root/'results'/case['id']).glob('attempt-*/complete.json'))
        if not completed: missing.append(case['id']); continue
        if len(completed) != 1: raise ValueError('multiple completed attempts need explicit adjudication')
        path = completed[0]; row = json.loads(path.read_text()); identity = row['identity']
        if identity['case'] != case or identity['backend'] != backend or row['steps'] != plan['steps']:
            raise ValueError('case/backend/budget mismatch')
        for field, name in [('source_sha256', 'source-sha256.json'), ('plan_sha256', 'plan.json'),
                            ('assets_sha256', 'assets-sha256.json'), ('prefix_file_sha256', 'frozen-prefix.pt')]:
            if identity[field] != sha256(root/name): raise ValueError('identity mismatch: '+field)
        for field, name in [('adapter_sha256', 'adapter.pt'), ('metrics_sha256', 'metrics.jsonl'), ('config_sha256', 'config.json')]:
            if row[field] != sha256(path.parent/name): raise ValueError('result hash mismatch: '+field)
        metrics = [json.loads(x) for x in (path.parent/'metrics.jsonl').read_text().splitlines()]
        if [x['step'] for x in metrics] != list(range(1, plan['steps']+1)): raise ValueError('step coverage')
        if row['final_prefix_sha256'] != identity['prefix_tensor_sha256']: raise ValueError('prefix changed')
        for key in ('initial_validation', 'final_validation', 'test'):
            values = row[key]['per_block_ce']
            if not all(math.isfinite(x) for x in values) or abs(statistics.mean(values)-row[key]['ce']) > 1e-10:
                raise ValueError('loss arithmetic')
        results.append(row)
    summary = dict(backend=backend, complete=not missing, missing=missing, results=results,
                   scope=plan['scope'])
    if missing:
        write(root/'INCOMPLETE.json', summary); raise RuntimeError(f'{len(missing)} missing trials')
    baseline = {r['identity']['seed']: r for r in results if r['identity']['case']['method']=='frozen_budget_swa'}
    metrics = {}
    for method in plan['methods']:
        rows = [r for r in results if r['identity']['case']['method']==method]
        deltas = [r['test']['ce']-baseline[r['identity']['seed']]['test']['ce'] for r in rows]
        metrics[method] = dict(mean_test_ce=statistics.mean(r['test']['ce'] for r in rows),
            paired_ce_vs_budget_swa=deltas, mean_paired_ce=statistics.mean(deltas),
            median_step_seconds=[r['median_step_seconds'] for r in rows])
    summary['metrics'] = metrics; write(root/'REPORT.json', summary)
    lines = ['# T-PPR block-router pilot', '', plan['scope'], '',
             f'Backend: {backend}. All {len(results)} trials verified.', '',
             '| Method | Mean test CE | Paired CE vs budget SWA |', '|---|---:|---:|']
    for method, row in metrics.items():
        lines.append(f"| {method} | {row['mean_test_ce']:.6f} | {row['mean_paired_ce']:+.6f} |")
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'trial', 'report'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--backend', choices=['reference', 'triton'], required=True)
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.action == 'prepare': prepare(args.root, args.backend)
    elif args.action == 'trial': trial(args.root, args.index, args.backend, args.attempt)
    else: report(args.root, args.backend)
