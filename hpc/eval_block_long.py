"""All57+57 full articles from validation-selected long-uptraining checkpoints."""
import argparse
import json
import os
import time
from pathlib import Path

import torch

from virtualsink.uptraining.block_long import COMMON, atomic_json, build_model, verify_files
from virtualsink.uptraining.recurrent_data import TokenDocuments
from virtualsink.uptraining.train_recurrent import load_checkpoint, token_losses

POLICIES = dict(block={}, no_memory=dict(read_memory=False), zero_values=dict(zero_memory_values=True),
                virtual_disabled=dict(read_memory=False, read_null=False),
                null=dict(read_memory=False), fifo=dict(read_memory=False, read_null=False))
BANDS = (('0-4K', 0, 4096), ('4-8K', 4096, 8192),
         ('8-12K', 8192, 12288), ('12-16K', 12288, 16384))


def regions(losses, start):
    result = {}
    for name, lower, upper in (('all', 0, 10**9), ('post_eviction', 128, 10**9),
                              ('post_publication', 255, 10**9), *BANDS):
        left, right = max(0, lower - start), min(len(losses), upper - start)
        selected = losses[left:right] if right > left else losses[:0]
        result[name] = dict(tokens=selected.numel(), loss_sum=selected.sum().item())
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--policy', choices=tuple(POLICIES), required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('requires Slurm GPU allocation')
    plan, manifest, data_dir = verify_files(args.root)
    if plan['common'] != COMMON:
        raise ValueError('configuration mismatch')
    arm = args.policy if args.policy in ('null', 'fifo') else 'block'
    run = args.root / 'runs' / arm
    trained = json.loads((run / 'complete.json').read_text())
    if trained['status'] != 'complete' or trained['step'] != 2048:
        raise RuntimeError('full2048 training required')
    saved = load_checkpoint(run / 'best.pt')
    expected = dict(arm=arm, common=COMMON, data_sha256=plan['data_manifest_sha256'], sources=plan['source_sha256'])
    if saved['identity'] != expected:
        raise ValueError('selected checkpoint identity mismatch')
    selected_step = saved['step']
    if not 256 <= selected_step <= 2048 or selected_step % 256:
        raise ValueError('invalid selection step')
    model = build_model(manifest, COMMON, 'cpu')
    model.load_state_dict(saved['model'])
    del saved
    model.cuda().eval()
    model.checkpointing = False
    destination = args.root / 'eval' / args.policy
    destination.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    reports = {}
    with (destination / 'scores.jsonl').open('w') as output:
        for split in ('test', 'validation'):
            data = TokenDocuments(data_dir, split, model.base.config.vocab_size)
            if len(data) != 57:
                raise ValueError('requires the original57-article split')
            order = sorted(range(len(data)), key=lambda i: (-data.length(i), i))
            totals = {}
            for document in order:
                state = None
                limit = data.length(document) - 1
                if limit > 16384:
                    raise ValueError('unexpected article length')
                for start in range(0, limit, 256):
                    inputs, targets = data.segment(document, start, min(256, limit - start))
                    result = model(inputs.cuda(), state, diagnostics=True, **POLICIES[args.policy])
                    state = result.state
                    losses = token_losses(model, result.hidden, targets.cuda(), 8).double()
                    if not torch.isfinite(losses).all():
                        raise FloatingPointError('nonfinite evaluation loss')
                    bands = regions(losses, start)
                    for name, row in bands.items():
                        total = totals.setdefault(name, dict(tokens=0, loss_sum=0., documents=set()))
                        total['tokens'] += row['tokens']
                        total['loss_sum'] += row['loss_sum']
                        if row['tokens']:
                            total['documents'].add(document)
                    row = dict(policy=args.policy, split=split, document=document,
                        document_predictions=limit, start=start, tokens=losses.numel(),
                        losses=losses.cpu().tolist(), bands=bands,
                        mean_role_mass=result.diagnostics.mean((0, 1, 2, 3)).cpu().tolist(),
                        mean_role_mass_by_layer_head=result.diagnostics.mean((1, 3)).cpu().tolist())
                    output.write(json.dumps(row) + '\n'); output.flush()
                    if (start + losses.numel()) % 4096 == 0 or start + losses.numel() == limit:
                        print(json.dumps(dict(event='evaluation_progress', policy=args.policy, split=split,
                            document=document, position=start + losses.numel(), limit=limit)), flush=True)
            expected_tokens = manifest['splits'][split]['tokens'] - len(data)
            if totals['all']['tokens'] != expected_tokens:
                raise AssertionError('incomplete full-article coverage')
            reports[split] = {name: dict(tokens=row['tokens'], articles=len(row['documents']),
                ce=row['loss_sum'] / row['tokens'] if row['tokens'] else None) for name, row in totals.items()}
    atomic_json(destination / 'result.json', dict(status='completed', policy=args.policy,
        selected_step=selected_step, trained_step=2048, job=os.environ['SLURM_JOB_ID'], reports=reports,
        seconds=time.monotonic() - started))
    print('BLOCK_LONG_FULL_EVALUATION_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
