"""Evaluation-only paired gate intervention on the immutable T-PPR checkpoints.

Imports the original pilot runtime from its frozen release, never the current
workspace implementation. No optimizer, backward pass, or new checkpoint is used.
"""
import argparse
from dataclasses import replace
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

import torch


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def parameter_digest(model):
    """Hash exact parameter bytes, including all frozen backbone parameters."""
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        value = parameter.detach().cpu().contiguous()
        digest.update(name.encode()); digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode()); digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def load_adapter(model, state, parameter_groups):
    """Reject incomplete or extra adapter tensors before changing model state."""
    parameter_groups(model, 'attention')
    expected = {n for n, p in model.named_parameters() if p.requires_grad}
    if set(state) != expected:
        raise ValueError('adapter tensor names do not match trained attention parameters')
    parameters = dict(model.named_parameters())
    for name, value in state.items():
        if value.shape != parameters[name].shape or value.dtype != parameters[name].dtype:
            raise ValueError('adapter tensor shape/dtype mismatch: '+name)
        if not torch.isfinite(value).all(): raise ValueError('nonfinite adapter tensor: '+name)
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys or set(result.missing_keys) & expected:
        raise ValueError('adapter state failed to load')
    for parameter in model.parameters(): parameter.requires_grad_(False)
    model.eval()


def validate_scores(actual, expected=None, tolerance=1e-6):
    values = actual['per_block_ce']
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError('empty/nonfinite evaluation scores')
    if abs(statistics.mean(values)-actual['ce']) > 1e-12:
        raise ValueError('evaluation mean mismatch')
    if abs(math.exp(actual['ce'])-actual['ppl']) > 1e-10:
        raise ValueError('evaluation perplexity mismatch')
    if expected is None: return 0.
    if len(values) != len(expected['per_block_ce']): raise ValueError('evaluation coverage mismatch')
    error = max(abs(a-b) for a, b in zip(values, expected['per_block_ce']))
    if error > tolerance:
        raise ValueError(f'original checkpoint reproduction failed: {error} > {tolerance}')
    return error


def import_original(source):
    """The Slurm PYTHONPATH is also pinned to source/release/src."""
    original_src = (source/'release/src').resolve()
    sys.path.insert(0, str(original_src))
    import virtualsink
    if not Path(virtualsink.__file__).resolve().is_relative_to(original_src):
        raise ValueError('wrong virtualsink runtime imported')
    path = source/'release/hpc/run_temporal_ppr.py'
    spec = importlib.util.spec_from_file_location('original_ppr_runtime', path)
    runtime = importlib.util.module_from_spec(spec); spec.loader.exec_module(runtime)
    return runtime


def verify_experiment(root):
    plan = json.loads((root/'plan.json').read_text())
    for name, digest in json.loads((root/'source-sha256.json').read_text()).items():
        if sha256(root/'release'/name) != digest: raise ValueError('diagnostic source changed: '+name)
    source = Path(plan['source_root'])
    for name, digest in plan['original_root_hashes'].items():
        if sha256(source/name) != digest: raise ValueError('original root changed: '+name)
    return plan, source


def evaluate_case(root, index):
    plan, source = verify_experiment(root)
    runtime = import_original(source)
    source_plan = runtime.verify(source)  # verifies original sources + actual model/token bytes
    item = plan['cases'][index]
    case = item['case']
    folder = root/'results'/case['id']
    folder.mkdir(parents=True, exist_ok=False)
    try:
        runtime.setup(case['seed'])
        original_dir = source/item['directory']
        for name, digest in item['file_hashes'].items():
            if sha256(original_dir/name) != digest: raise ValueError('original case changed: '+name)
        original = json.loads((original_dir/'complete.json').read_text())
        if original['identity']['case'] != case: raise ValueError('wrong original case')
        if original['identity']['backend'] != plan['backend']: raise ValueError('wrong original backend')
        model = runtime.load_native(source/'assets/model', source_plan['chunk_size']).cuda()
        cfg = runtime.RouterConfig(**case['router'], backend=plan['backend'])
        runtime.configure(model, source, cfg)
        state = torch.load(original_dir/'adapter.pt', map_location='cpu')
        load_adapter(model, state, runtime.parameter_groups)
        del state
        before = parameter_digest(model)
        prefix_before = runtime.prefix_digest(model)
        if prefix_before != original['final_prefix_sha256']:
            raise ValueError('wrong canonical frozen prefix')
        datasets = runtime.data_sets(source, source_plan)
        tokens = {}
        for split, count_key in [('validation', 'validation_blocks'), ('test', 'test_blocks')]:
            digest = hashlib.sha256()
            for i in range(source_plan[count_key]): digest.update(datasets[split][i].numpy().tobytes())
            tokens[split] = digest.hexdigest()
        print('CASE_START', case['id'], 'trained_gate', cfg.gate, flush=True)
        write(folder/'identity.json', dict(case=case, diagnostic_plan_sha256=sha256(root/'plan.json'),
            diagnostic_source_sha256=sha256(root/'source-sha256.json'),
            original_adapter_sha256=item['file_hashes']['adapter.pt'], parameter_sha256=before,
            prefix_sha256=prefix_before, evaluation_token_sha256=tokens,
            original_root_hashes=plan['original_root_hashes'],
            gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
            job=os.environ['SLURM_JOB_ID'], node=os.uname().nodename))
        modes = {}
        for label, configuration in [('original', cfg), ('bias_disabled', replace(cfg, gate='none'))]:
            runtime.install_temporal_ppr(model, configuration)
            began = time.monotonic()
            scores = {}
            for split, count_key, original_key in [('validation', 'validation_blocks', 'final_validation'),
                                                   ('test', 'test_blocks', 'test')]:
                result = runtime.evaluate(model, datasets[split], source_plan[count_key], source_plan['chunk_size'])
                error = validate_scores(result, original[original_key] if label=='original' else None,
                                        plan['reproduction_ce_atol'])
                result['original_reproduction_max_ce_error'] = error if label=='original' else None
                scores[split] = result
            modes[label] = scores
            write(folder/(label+'.json'), scores)
            print('EVALUATED', case['id'], label, scores['validation']['ce'], scores['test']['ce'],
                  'seconds', time.monotonic()-began, flush=True)
        after = parameter_digest(model)
        prefix_after = runtime.prefix_digest(model)
        if before != after or prefix_before != prefix_after:
            raise ValueError('evaluation changed trained parameters or frozen KV')
        if case['router']['gate']=='none':
            for split in ['validation', 'test']:
                if modes['original'][split]['per_block_ce'] != modes['bias_disabled'][split]['per_block_ce']:
                    raise ValueError('ungated repeatability control is not bitwise identical')
        result = dict(case=case, modes=modes,
            parameter_sha256_before=before, parameter_sha256_after=after,
            prefix_sha256_before=prefix_before, prefix_sha256_after=prefix_after,
            original_adapter_sha256=item['file_hashes']['adapter.pt'],
            identity_sha256=sha256(folder/'identity.json'),
            diagnostic_plan_sha256=sha256(root/'plan.json'),
            diagnostic_source_sha256=sha256(root/'source-sha256.json'),
            original_score_sha256=sha256(folder/'original.json'),
            disabled_score_sha256=sha256(folder/'bias_disabled.json'),
            deltas={split:modes['bias_disabled'][split]['ce']-modes['original'][split]['ce']
                    for split in ['validation', 'test']})
        write(folder/'complete.json', result)
        print('CASE_COMPLETE', case['id'], result['deltas'], flush=True)
    except BaseException as exc:
        write(folder/'FAILED.json', dict(case=case, type=type(exc).__name__, message=str(exc)))
        raise


def report(root):
    plan, source = verify_experiment(root)
    rows = []; missing = []
    for item in plan['cases']:
        case = item['case']; folder = root/'results'/case['id']
        if not (folder/'complete.json').exists(): missing.append(case['id']); continue
        row = json.loads((folder/'complete.json').read_text())
        if row['case'] != case: raise ValueError('case mismatch')
        for field, name in [('diagnostic_plan_sha256', 'plan.json'), ('diagnostic_source_sha256', 'source-sha256.json')]:
            if row[field] != sha256(root/name): raise ValueError('diagnostic identity changed')
        for field, name in [('identity_sha256', 'identity.json'), ('original_score_sha256', 'original.json'),
                            ('disabled_score_sha256', 'bias_disabled.json')]:
            if row[field] != sha256(folder/name): raise ValueError('result file changed')
        if row['parameter_sha256_before'] != row['parameter_sha256_after']:
            raise ValueError('model weights changed')
        if row['prefix_sha256_before'] != row['prefix_sha256_after']:
            raise ValueError('frozen prefix changed')
        if row['original_adapter_sha256'] != item['file_hashes']['adapter.pt']:
            raise ValueError('checkpoint mismatch')
        for name, digest in item['file_hashes'].items():
            if sha256(source/item['directory']/name) != digest:
                raise ValueError('original checkpoint evidence changed: '+name)
        previous = json.loads((source/item['directory']/'complete.json').read_text())
        for mode in ['original', 'bias_disabled']:
            for split in ['validation', 'test']:
                expected = previous['final_validation' if split=='validation' else 'test'] if mode=='original' else None
                validate_scores(row['modes'][mode][split], expected, plan['reproduction_ce_atol'])
        for split in ['validation', 'test']:
            actual = row['modes']['bias_disabled'][split]['ce']-row['modes']['original'][split]['ce']
            if abs(actual-row['deltas'][split]) > 1e-12: raise ValueError('paired delta arithmetic')
        if case['router']['gate']=='none' and any(row['deltas'].values()):
            raise ValueError('repeatability control changed')
        rows.append(row)
    if missing:
        write(root/'INCOMPLETE.json', dict(complete=False, missing=missing, completed=len(rows)))
        raise RuntimeError(f'{len(missing)} missing cases')
    groups = {}
    for method in plan['methods']:
        selected = sorted([r for r in rows if r['case']['method']==method], key=lambda r:r['case']['seed'])
        if len(selected) != 3: raise ValueError('seed coverage mismatch')
        groups[method] = {}
        for split in ['validation', 'test']:
            deltas = [r['deltas'][split] for r in selected]
            groups[method][split] = dict(
                original_ce=statistics.mean(r['modes']['original'][split]['ce'] for r in selected),
                disabled_ce=statistics.mean(r['modes']['bias_disabled'][split]['ce'] for r in selected),
                mean_disabled_minus_original=statistics.mean(deltas),
                seed_deltas={str(r['case']['seed']):r['deltas'][split] for r in selected},
                wins=sum(x<0 for x in deltas), ties=sum(x==0 for x in deltas))
    result = dict(complete=True, cases=len(rows), groups=groups, results=rows, scope=plan['scope'])
    write(root/'REPORT.json', result)
    lines = ['# Saved-checkpoint gate crossover', '', plan['scope'], '',
             'All 18 checkpoints verified. No training or parameter updates.', '',
             'Negative delta means disabling the evaluation bias improves CE.', '',
             '| Trained method | Validation: original | Validation: off | Test: original | Test: off | Test delta |',
             '|---|---:|---:|---:|---:|---:|']
    for method, group in groups.items():
        v, t = group['validation'], group['test']
        lines.append(f"| {method} | {v['original_ce']:.6f} | {v['disabled_ce']:.6f} | {t['original_ce']:.6f} | {t['disabled_ce']:.6f} | {t['mean_disabled_minus_original']:+.6f} |")
    lines += ['', 'Weights, frozen KV, inputs and router configuration are fixed except gate=none. Routes are recomputed from the intervened hidden states at subsequent layers; this is an end-to-end inference intervention, not a frozen-route attention-only comparison.',
              '', 'Three data-order seeds share the same held-out examples. These reused validation/test blocks support a diagnostic, not new generalization or significance claims. Original-gate reproduction and repeatability controls must pass.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(groups, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['case', 'report'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--index', type=int, default=0)
    args = parser.parse_args()
    if args.action=='case': evaluate_case(args.root, args.index)
    else: report(args.root)
