"""Slurm-only staged SmolLM2-135M alternating-window experiment."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch
from virtualsink.uptraining.alternating_windows import configure, WindowDecoder
from virtualsink.uptraining.native import load_native
from virtualsink.pretraining.train import language_loss

MODEL = 'HuggingFaceTB/SmolLM2-135M'
REVISION = '93efa2f097d58c2a74874c7e644dbc9b0cee75a2'
SEEDS = [1729, 2718, 3141]
PILOT_ARMS = ['alternating', 'wide', 'local']
LARGE_ARMS = PILOT_ARMS + ['full']
RECIPES = {'pilot': dict(steps=64, accumulation=2, length=4096, lr=2e-5),
           'large': dict(steps=256, accumulation=4, length=4096, lr=2e-5)}
OLD = Path('/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3')
MIX = Path('/cluster/users/alex116u1/data/smollm-scratch-20260910')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def prepare(root):
    if (root / 'data-manifest.json').exists():
        verify(root)
        print('REUSED_PREPARATION_VERIFIED', flush=True)
        return
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer
    directory = snapshot_download(MODEL, revision=REVISION, local_dir=str(root / 'model'),
        allow_patterns=['config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json'])
    tokenizer = Tokenizer.from_file(str(Path(directory) / 'tokenizer.json'))
    # Reusing existing training IDs is permitted only after exact tokenizer-model
    # and added-token agreement, not a vocabulary-size assumption.
    old_tokenizers = list((MIX / 'hf-cache/hub/models--HuggingFaceTB--cosmo2-tokenizer/snapshots').glob('*/tokenizer.json'))
    assert len(old_tokenizers) == 1
    old = json.loads(old_tokenizers[0].read_text()); new = json.loads((root / 'model/tokenizer.json').read_text())
    assert old['model'] == new['model'] and old['added_tokens'] == new['added_tokens'], 'token ID mapping mismatch'
    data = root / 'data'; data.mkdir(exist_ok=True)
    metadata = json.loads((MIX / 'data/manifest.json').read_text())
    entry = metadata['sources']['fineweb']['splits']['train']
    train = MIX / 'data' / entry['file']
    assert sha(train) == entry['sha256']
    assert entry['tokens'] > 256 * 4 * 4096 + 1
    if not (data / 'train.bin').exists():
        (data / 'train.bin').symlink_to(train)
    original = json.loads((OLD / 'manifest.json').read_text())
    records = []
    for split in ['validation', 'test']:
        tokens = []; boundaries = []
        for book in original['books'][split]:
            filename = ('validation-' if split == 'validation' else '') + Path(book['file']).name
            source = OLD / 'data' / filename
            assert sha(source) == book['sha256']
            encoded = tokenizer.encode(source.read_text(), add_special_tokens=False).ids
            boundaries.append(dict(file=book['file'], start=len(tokens), tokens=len(encoded), sha256=book['sha256']))
            tokens.extend(encoded); tokens.append(0)
        ids = np.array(tokens, dtype='<i8')
        required = 65537 if split == 'validation' else 400001
        assert len(ids) >= required, (split, len(ids), required)
        np.save(data / (split + '.npy'), ids, allow_pickle=False)
        records.append(dict(split=split, tokens=len(ids), books=boundaries,
                            sha256=sha(data / (split + '.npy'))))
    assets = {str(p): sha(p) for p in sorted((root / 'model').glob('*')) if p.is_file()}
    assets[str(data / 'train.bin')] = entry['sha256']
    assets.update({str(data / (r['split'] + '.npy')): r['sha256'] for r in records})
    write(root / 'data-manifest.json', dict(model=MODEL, revision=REVISION, assets=assets,
        tokenizer_model_and_added_tokens_equal=True, train=entry, evaluation=records,
        stream='PG19 books concatenated with EOS; no cache reset at book boundaries; not a single natural document',
        training='FineWeb-Edu fixed nonrepeating prefix; PG19 validation/test excluded'))
    print('PREPARATION_COMPLETE', flush=True)


def verify(root):
    for name, expected in json.loads((root / 'source-sha256.json').read_text()).items():
        assert sha(root / 'release' / name) == expected, ('source', name)
    manifest = json.loads((root / 'data-manifest.json').read_text())
    for name, expected in manifest['assets'].items():
        assert sha(name) == expected, ('asset', name)
    return manifest


def load(root, arm):
    model = load_native(root / 'model', chunk_size=64)
    configure(model, arm)
    return model.cuda()


@torch.no_grad()
def block_eval(model, ids, length=4096, count=8):
    model.eval(); values = []
    for i in range(count):
        offset = i * length
        batch = torch.tensor(ids[offset:offset + length + 1].copy(), device='cuda')[None]
        assert batch.shape[1] == length + 1
        loss, _ = language_loss(model, batch)
        values.append(loss.item())
    return dict(ce=float(np.mean(values)), blocks=values, predictions=count * length)


@torch.no_grad()
def stream_eval(model, ids, predictions, output=None):
    assert len(ids) >= predictions + 1
    model.eval(); decoder = WindowDecoder(model); started = time.monotonic()
    losses = np.empty(predictions, dtype=np.float32)
    for start in range(0, predictions, 64):
        end = min(start + 64, predictions)
        batch = torch.tensor(ids[start:end + 1].copy(), device='cuda')
        hidden = decoder.hidden(batch[:-1])
        scores = model.lm_head(hidden)
        values = torch.nn.functional.cross_entropy(scores.float(), batch[1:], reduction='none')
        assert torch.isfinite(values).all()
        losses[start:end] = values.cpu().numpy()
        if end % 8192 == 0:
            print('STREAM', end, predictions, float(losses[:end].mean()), flush=True)
    result = dict(predictions=predictions, ce=float(losses.astype(np.float64).mean()),
        post_eviction_ce=float(losses[2048:].astype(np.float64).mean()),
        beyond_ten_windows_ce=float(losses[20480:].astype(np.float64).mean()),
        elapsed_seconds=time.monotonic()-started,
        target_ids_sha256=hashlib.sha256(np.asarray(ids[1:predictions+1], dtype='<i8').tobytes()).hexdigest(),
        retained_kv_elements=sum(k.numel()+v.numel() for k, v in decoder.cache),
        windows=decoder.windows, position_policy='cache-relative raw-key rotation; ordinary RoPE relative distances')
    if output:
        np.save(output / 'losses.npy', losses, allow_pickle=False)
    return result


@torch.no_grad()
def parity(model, ids):
    # Cross first wide-window eviction on the real checkpoint; compare an
    # independently implemented parallel attention path with several chunks.
    ids = torch.tensor(ids[:2177].astype(np.int64), device='cuda')
    expected = model.model(ids[None]).last_hidden_state[0]
    decoder = WindowDecoder(model)
    actual = torch.cat([decoder.hidden(ids[i:i+64]) for i in range(0, len(ids), 64)])
    torch.testing.assert_close(actual, expected, atol=.003, rtol=.0003)
    return dict(tokens=len(ids), max_hidden_error=(actual-expected).abs().max().item(),
                cache_lengths=[k.shape[2] for k, v in decoder.cache])


def gate(root):
    verify(root)
    train_ids = np.memmap(root / 'data/train.bin', dtype='<u4', mode='r')
    results = {}
    for arm in PILOT_ARMS:
        model = load(root, arm)
        results[arm] = parity(model, train_ids)
        model.train(); model.gradient_checkpointing_enable()
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=1e-6, foreach=False)
        batch = torch.tensor(train_ids[:4097].astype(np.int64), device='cuda')[None]
        for i in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss, _ = language_loss(model, batch)
            assert torch.isfinite(loss)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            print('GATE_UPDATE', arm, i+1, loss.item(), norm.item(), flush=True)
        # Require an actual full model+Adam checkpoint roundtrip.
        path = root / ('gate-' + arm + '.pt')
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict()), path)
        state = torch.load(path, map_location='cpu')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        del state, optimizer, parameters, model, loss, batch
        path.unlink(); torch.cuda.empty_cache()
    write(root / 'correctness.json', dict(passed=True, arms=results))


def checkpoint(path, model, optimizer, step, identity):
    temp = path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
        identity=identity, cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), temp)
    temp.replace(path)


def train(root, stage, task):
    verify(root)
    assert json.loads((root / 'correctness.json').read_text())['passed']
    arms = PILOT_ARMS if stage == 'pilot' else LARGE_ARMS
    seed = SEEDS[0] if stage == 'pilot' else SEEDS[task // len(arms)]
    arm = arms[task % len(arms)]
    if stage == 'large':
        assert json.loads((root / 'pilot-decision.json').read_text())['advance']
    cfg = RECIPES[stage]
    out = root / stage / (arm + '-' + str(seed)); out.mkdir(parents=True, exist_ok=True)
    if (out / 'complete.json').exists():
        print('ALREADY_COMPLETE', out, flush=True); return
    torch.manual_seed(seed)
    model = load(root, arm)
    model.gradient_checkpointing_enable()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=.01, foreach=False)
    data = np.memmap(root / 'data/train.bin', dtype='<u4', mode='r')
    offsets = np.random.RandomState(seed).permutation((len(data)-1)//cfg['length']) * cfg['length']
    assert len(offsets) >= cfg['steps'] * cfg['accumulation']
    validation = np.load(root / 'data/validation.npy', mmap_mode='r')
    identity = dict(stage=stage, arm=arm, seed=seed, recipe=cfg,
        data_manifest_sha256=sha(root / 'data-manifest.json'), source_sha256=sha(root / 'source-sha256.json'),
        model_sha256=sha(root / 'model/model.safetensors'))
    start = 0
    if (out / 'last.pt').exists():
        state = torch.load(out / 'last.pt', map_location='cpu')
        assert state['identity'] == identity
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['cpu_rng']); torch.cuda.set_rng_state_all(state['cuda_rng'])
        start = state['step']; del state
    else:
        write(out / 'identity.json', identity)
        initial = block_eval(model, validation)
        if arm != 'full':
            initial['stream'] = stream_eval(model, validation, 32768)
        write(out / 'initial.json', initial)
    stopping = [False]
    signal.signal(signal.SIGUSR1, lambda *unused: stopping.__setitem__(0, True))
    signal.signal(signal.SIGTERM, lambda *unused: stopping.__setitem__(0, True))
    torch.cuda.reset_peak_memory_stats()
    began = time.monotonic()
    with (out / 'metrics.jsonl').open('a') as log:
        for step in range(start, cfg['steps']):
            model.train(); optimizer.zero_grad(set_to_none=True); ce = 0.
            lr = cfg['lr'] * min((step + 1) / 8, 1.) * (.1 + .9 * .5 * (1 + math.cos(math.pi * step / cfg['steps'])))
            for group in optimizer.param_groups:
                group['lr'] = lr
            tick = time.monotonic()
            for micro in range(cfg['accumulation']):
                offset = int(offsets[step * cfg['accumulation'] + micro])
                batch = torch.tensor(data[offset:offset + cfg['length'] + 1].astype(np.int64), device='cuda')[None]
                assert batch.shape[1] == cfg['length'] + 1
                loss, _ = language_loss(model, batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite training loss')
                (loss / cfg['accumulation']).backward(); ce += loss.item() / cfg['accumulation']
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            row = dict(step=step+1, ce=ce, gradient_norm=norm.item(), lr=lr,
                step_seconds=time.monotonic()-tick, elapsed_seconds=time.monotonic()-began,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                predictions=(step+1)*cfg['accumulation']*cfg['length'])
            if (step+1) % 16 == 0:
                row['validation'] = block_eval(model, validation)
            log.write(json.dumps(row, allow_nan=False)+'\n'); log.flush()
            print(json.dumps(row, allow_nan=False), flush=True)
            checkpoint(out / 'last.pt', model, optimizer, step+1, identity)
            if stopping[0]:
                print('PAUSED_AT_COMPLETED_UPDATE', step+1, flush=True)
                return
    del optimizer, params
    torch.cuda.empty_cache()
    final = block_eval(model, validation)
    if arm != 'full':
        final['stream'] = stream_eval(model, validation, 32768)
    write(out / 'complete.json', dict(identity=identity, steps=cfg['steps'], final=final,
        peak_allocated_bytes=torch.cuda.max_memory_allocated()))


def decide(root):
    records = {}; reasons = []
    for arm in PILOT_ARMS:
        out = root / 'pilot' / (arm + '-' + str(SEEDS[0]))
        complete = json.loads((out / 'complete.json').read_text())
        initial = json.loads((out / 'initial.json').read_text())
        rows = [json.loads(line) for line in (out / 'metrics.jsonl').read_text().splitlines()]
        rows = {r['step']: r for r in rows}
        assert set(rows) == set(range(1, RECIPES['pilot']['steps'] + 1))
        assert complete['steps'] == RECIPES['pilot']['steps']
        assert complete['identity']['source_sha256'] == sha(root / 'source-sha256.json')
        for r in rows.values():
            assert all(math.isfinite(r[k]) for k in ['ce', 'gradient_norm', 'step_seconds'])
        first = np.mean([rows[i]['ce'] for i in range(1, 9)])
        last = np.mean([rows[i]['ce'] for i in range(57, 65)])
        if last > first * 1.05:
            reasons.append(arm + ': training loss rises by more than 5%')
        if complete['final']['ce'] > initial['ce'] + .01:
            reasons.append(arm + ': held-out block loss worsens by more than .01 nats')
        records[arm] = dict(initial=initial, final=complete['final'],
            mean_step_seconds=float(np.mean([r['step_seconds'] for r in rows.values()])),
            peak_allocated_bytes=complete['peak_allocated_bytes'])
    alt, base = records['alternating'], records['wide']
    for metric in ['ce', 'post_eviction_ce', 'beyond_ten_windows_ce']:
        if alt['final']['stream'][metric] > base['final']['stream'][metric] + math.log(1.03):
            reasons.append('alternating exceeds matched wide 3% PPL margin: ' + metric)
    if alt['final']['stream']['ce'] > base['initial']['stream']['ce'] + math.log(1.03):
        reasons.append('alternating exceeds frozen wide baseline by more than 3% PPL')
    assert len({r['final']['stream']['target_ids_sha256'] for r in records.values()}) == 1
    write(root / 'pilot-decision.json', dict(advance=not reasons, reasons=reasons, records=records,
        margin_ppl=1.03, selection='fixed final update; validation only; no test access',
        limitation='one-seed feasibility gate, not statistical noninferiority or a retrieval guarantee'))
    print('PILOT_DECISION', 'ADVANCE' if not reasons else 'STOP', reasons, flush=True)


def evaluate(root, task):
    verify(root)
    assert json.loads((root / 'pilot-decision.json').read_text())['advance']
    # Twelve trained arms plus a frozen original checkpoint under wide FIFO.
    if task == 12:
        arm, seed = 'wide', None
    else:
        arm, seed = LARGE_ARMS[task % 4], SEEDS[task // 4]
    out = root / 'evaluation' / ('frozen-wide' if seed is None else arm + '-' + str(seed))
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'complete.json').exists():
        return
    model = load(root, arm)
    checkpoint_hash = None
    if seed is not None:
        source = root / 'large' / (arm + '-' + str(seed))
        assert json.loads((source / 'complete.json').read_text())['steps'] == RECIPES['large']['steps']
        checkpoint_hash = sha(source / 'last.pt')
        state = torch.load(source / 'last.pt', map_location='cpu'); model.load_state_dict(state['model']); del state
    ids = np.load(root / 'data/test.npy', mmap_mode='r')
    if arm == 'full':
        # Exact native full attention on separate 8192-token segments; explicitly
        # not full causal attention over a 400K-token retained cache.
        results = block_eval(model, ids, length=8192, count=48)
        results['policy'] = 'full attention, reset every 8192 inputs; 393216 predictions'
    else:
        results = stream_eval(model, ids, 400000, out)
        results['policy'] = 'continuous bounded-cache 400000 predictions'
    # Common exact targets/context protocol across ALL arms, including full.
    results['common_8192_block_eval'] = block_eval(model, ids, length=8192, count=48)
    results['checkpoint_sha256'] = checkpoint_hash
    results['data_manifest_sha256'] = sha(root / 'data-manifest.json')
    write(out / 'complete.json', results)


def report(root):
    all_results = {}
    for task in range(13):
        name = 'frozen-wide' if task == 12 else LARGE_ARMS[task % 4] + '-' + str(SEEDS[task // 4])
        all_results[name] = json.loads((root / 'evaluation' / name / 'complete.json').read_text())
    deltas = []
    for seed in SEEDS:
        alt, base = all_results['alternating-'+str(seed)], all_results['wide-'+str(seed)]
        assert alt['target_ids_sha256'] == base['target_ids_sha256']
        deltas.append({k: alt[k]-base[k] for k in ['ce', 'post_eviction_ce', 'beyond_ten_windows_ce']})
    write(root / 'report.json', dict(results=all_results, paired_ce_deltas=deltas,
        mean_paired_ce_delta={k: float(np.mean([d[k] for d in deltas])) for k in deltas[0]},
        limitations=['Three training seeds; shared evaluation stream, not independent books',
            '400K is streaming processing length, not 400K directly addressable context',
            'Full-attention control is exact within 8192-token reset segments only',
            'Published PG19 test books have been inspected in earlier repository experiments']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'gate', 'train', 'decide', 'evaluate', 'report'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--stage', choices=list(RECIPES), default='pilot')
    p.add_argument('--task', type=int, default=None)
    args = p.parse_args()
    assert os.environ.get('SLURM_JOB_ID'), 'all compute must run inside Slurm'
    if args.mode in ['gate', 'train', 'evaluate']:
        assert torch.cuda.is_available()
        torch.set_num_threads(4)
    task = args.task if args.task is not None else int(os.environ.get('SLURM_ARRAY_TASK_ID', '0'))
    if args.mode == 'train':
        train(args.root, args.stage, task)
    elif args.mode == 'evaluate':
        evaluate(args.root, task)
    else:
        globals()[args.mode](args.root)


if __name__ == '__main__':
    main()
