"""Two frozen-value running-mean eviction policies on the pinned first book."""
import argparse, hashlib, json, math, os, time, traceback
from pathlib import Path
import numpy as np
import torch
from run_prefix_kv import load, sha, write, ASSETS
from run_random_prefix_kv import metrics
from virtualsink.uptraining.prefix_kv import install, capture
from virtualsink.uptraining.mean_evicted_kv import MeanEvictedKVDecoder

POLICIES = ['training_value', 'test_value']


@torch.no_grad()
def oracle(model, ids):
    """Independent official HF forward; its own raw-key sums and eviction."""
    from streaming_llm.pos_shift.modify_gpt_neox import enable_gpt_neox_pos_shift_attention
    teacher = load()
    enable_gpt_neox_pos_shift_attention(teacher)
    past = tuple((l.attention.virtual_keys[None].detach().clone(), l.attention.virtual_values[None].detach().clone()) for l in model.gpt_neox.layers)
    sums = [None]*len(past)
    counts = [0]*len(past)
    decoder = MeanEvictedKVDecoder(model)
    maximum = ce_error = key_error = 0.
    started = time.monotonic()
    frozen = [p[1].clone() for p in past]
    for i, token in enumerate(ids[:1536]):
        ref = teacher(token.reshape(1, 1), past_key_values=past, position_ids=torch.tensor([[past[0][0].shape[2]]], device='cuda'), use_cache=True)
        actual = decoder.step(token)
        torch.testing.assert_close(actual, ref.logits[0, 0], atol=.003, rtol=.0001)
        maximum = max(maximum, float((actual-ref.logits[0, 0]).abs().max()))
        target = ids[i+1:i+2]
        ce_error = max(ce_error, abs(float(torch.nn.functional.cross_entropy(actual[None], target))-float(torch.nn.functional.cross_entropy(ref.logits[0], target))))
        assert ce_error < .003
        updated = []
        for j, (k, v) in enumerate(ref.past_key_values):
            excess = max(0, k.shape[2]-1024)
            if excess:
                # Four protected virtual slots; earliest physical keys follow.
                evicted = k[:, :, 4:4+excess].double().sum(2)
                sums[j] = evicted if sums[j] is None else sums[j]+evicted
                counts[j] += excess
                virtual = (sums[j]/counts[j]).float()[:, :, None, :].expand(-1, -1, 4, -1)
                k = torch.cat((virtual, k[:, :, -1020:]), 2)
                v = torch.cat((v[:, :, :4], v[:, :, -1020:]), 2)
            updated.append((k, v))
            a = model.gpt_neox.layers[j].attention
            err = float((a.virtual_keys-k[0, :, :4]).abs().max())
            key_error = max(key_error, err)
            assert err < .003 and decoder.means[j].count == counts[j]
            assert torch.equal(a.virtual_values[None], frozen[j])
            assert torch.equal(v[:, :, :4], frozen[j])
        past = tuple(updated)
        if (i+1)%256 == 0:
            print('ORACLE', i+1, maximum, ce_error, key_error, flush=True)
    return {'predictions':1536, 'max_logit_error':maximum, 'max_target_ce_error':ce_error, 'max_memory_key_error':key_error, 'evicted_count':counts[0], 'values_unchanged':True, 'seconds':time.monotonic()-started, 'atol':.003, 'rtol':.0001}


@torch.no_grad()
def evaluate(root, index):
    policy = POLICIES[index]
    folder = root/'results'/policy
    folder.mkdir(exist_ok=False)
    started = time.monotonic()
    manifest = json.loads((root/'manifest.json').read_text())
    for name, expected in json.loads((root/'source-sha256.json').read_text()).items():
        assert sha(root/'release'/name) == expected
    for name, expected in manifest['assets'].items():
        assert sha(name) == expected
    assert sha(manifest['fit_checkpoint']) == manifest['fit_checkpoint_sha256']
    with np.load(ASSETS/'data/pythia28-test.npz') as data:
        tokens = data['book000'].astype('<i8', copy=True)
    assert hashlib.sha256(tokens.tobytes()).hexdigest() == manifest['target_ids_sha256']
    assert len(tokens)-1 == manifest['predictions']
    ids = torch.tensor(tokens, device='cuda')
    source = torch.load(manifest['fit_checkpoint'], map_location='cpu')
    model = load()
    test_capture = capture(model, ids[:1]) if policy == 'test_value' else None
    pairs = []
    for i, item in enumerate(source):
        key = item['key'].cuda()
        value = (test_capture[i][1] if test_capture is not None else item['value'].cuda())[:, :1].expand(-1, 4, -1).clone()
        pairs.append((key, value))
    torch.save([{'key':k.cpu(), 'value':v.cpu()} for k, v in pairs], folder/'initial.pt')
    identity = {'policy':policy, 'manifest_sha256':sha(root/'manifest.json'), 'initial_sha256':sha(folder/'initial.pt'), 'target_ids_sha256':manifest['target_ids_sha256'], 'training':False, 'test_value_capture':'single first article token with empty physical cache, before installing memory' if test_capture is not None else None}
    write(folder/'identity.json', identity)
    install(model, pairs, 1024)
    for p in model.parameters(): p.requires_grad_(False)
    write(folder/'status.json', {'phase':'validating'})
    validation = oracle(model, ids)
    write(folder/'validation.json', validation)
    print('VALIDATION_PASSED', policy, validation, flush=True)
    # Oracle mutated the keys; reset BOTH memory and cumulative counters.
    for layer, (key, value) in zip(model.gpt_neox.layers, pairs):
        layer.attention.virtual_keys.copy_(key)
        layer.attention.virtual_values.copy_(value)
    decoder = MeanEvictedKVDecoder(model)
    count = len(tokens)-1
    values = np.empty(count, dtype='<f8')
    mass = torch.zeros((24,16,4), device='cuda', dtype=torch.float64)
    scoring = time.monotonic()
    write(folder/'status.json', {'phase':'scoring'})
    for i in range(count):
        logits = decoder.step(ids[i])
        ce = float(torch.nn.functional.cross_entropy(logits[None], ids[i+1:i+2]))
        assert math.isfinite(ce)
        values[i] = ce
        mass += decoder.usage().double()
        if (i+1)%512 == 0:
            elapsed = time.monotonic()-scoring
            row = {'predictions':i+1, 'budget':count, 'scoring_seconds':elapsed, 'seconds_per_prediction':elapsed/(i+1), 'estimated_remaining_seconds':elapsed/(i+1)*(count-i-1), 'evicted_count':decoder.means[0].count, 'mean_virtual_attention':float((mass/(i+1)).sum(-1).mean())}
            write(folder/'progress.json', row)
            print('PROGRESS', json.dumps(row), flush=True)
    for layer, (_, value) in zip(model.gpt_neox.layers, pairs):
        assert torch.equal(layer.attention.virtual_values, value)
    assert all(s.count == count-1020 for s in decoder.means)
    np.save(folder/'losses.npy', values)
    torch.save([{'mean':s.mean(torch.float32).cpu(), 'count':s.count} for s in decoder.means], folder/'final-key-means.pt')
    result = {'policy':policy, 'predictions':count, 'metrics':metrics(values), 'identity_sha256':sha(folder/'identity.json'), 'losses_sha256':sha(folder/'losses.npy'), 'scoring_seconds':time.monotonic()-scoring, 'total_seconds':time.monotonic()-started, 'values_unchanged':True, 'evicted_count':decoder.means[0].count, 'mean_virtual_attention':float((mass/count).sum(-1).mean()), 'mean_virtual_attention_by_head_slot':(mass/count).cpu().tolist()}
    write(folder/'complete.json', result)
    write(folder/'status.json', {'phase':'completed'})
    print('COMPLETED', policy, result['metrics'], flush=True)


def report(root):
    manifest = json.loads((root/'manifest.json').read_text())
    result = {'baselines':{}, 'policies':{}, 'missing':[]}
    for name, pin in manifest['baselines'].items():
        for filename, expected in pin['files'].items():
            assert sha(Path(pin['folder'])/filename) == expected
        v = np.load(Path(pin['folder'])/'losses.npy')[:manifest['predictions']]
        assert len(v) == manifest['predictions'] and np.isfinite(v).all()
        result['baselines'][name] = metrics(v)
    for policy in POLICIES:
        folder = root/'results'/policy
        if not (folder/'complete.json').exists():
            result['missing'].append(policy)
            continue
        row = json.loads((folder/'complete.json').read_text())
        identity = json.loads((folder/'identity.json').read_text())
        validation = json.loads((folder/'validation.json').read_text())
        assert identity['manifest_sha256'] == sha(root/'manifest.json')
        assert identity['target_ids_sha256'] == manifest['target_ids_sha256']
        assert identity['initial_sha256'] == sha(folder/'initial.pt')
        assert row['identity_sha256'] == sha(folder/'identity.json')
        assert row['losses_sha256'] == sha(folder/'losses.npy')
        assert validation['max_target_ce_error'] < .003 and validation['values_unchanged'] and row['values_unchanged']
        v = np.load(folder/'losses.npy')
        assert v.shape == (manifest['predictions'],) and np.isfinite(v).all()
        measured = metrics(v)
        for region in measured:
            assert abs(measured[region]['ce']-row['metrics'][region]['ce']) < 1e-12
        result['policies'][policy] = row
    if result['missing']:
        write(root/'INCOMPLETE.json', result)
        raise SystemExit(2)
    write(root/'statistics.json', result)
    lines = ['# Cumulative evicted-key mean with frozen first-token values', '', 'Same previously inspected first PG19 book; no training. Four slots share the cumulative raw-key mean after eviction, RoPE positions 0–3. Values are first training-token or first article-token values, repeated across the four slots and frozen.', '', '|Policy|Before eviction PPL|Post eviction PPL|Beyond 10 windows PPL|Last 16k PPL|', '|---|---:|---:|---:|---:|']
    rows = dict(result['baselines'])
    rows.update({k:v['metrics'] for k,v in result['policies'].items()})
    for name, row in rows.items():
        lines.append('|{}|{}|'.format(name, '|'.join('{:.6f}'.format(row[r]['ppl']) for r in ['before_eviction','post_eviction','beyond10windows','last16k'])))
    lines += ['', 'Post region starts at zero-based 1024, before uses first 1020 targets. Evictions update memory AFTER each prediction. The first key update occurs after prediction 1021; prediction 1022 first uses a mean. This changes attention geometry and may affect subsequent hidden states; no claim of equivalence to StreamingLLM or training benefit. One reused article provides limited evidence.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('REPORT_COMPLETE', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['evaluate','report'])
    p.add_argument('--root', required=True, type=Path)
    a = p.parse_args()
    if a.mode == 'report': report(a.root)
    else:
        try: evaluate(a.root, int(os.environ['SLURM_ARRAY_TASK_ID']))
        except Exception:
            folder = a.root/'results'/POLICIES[int(os.environ['SLURM_ARRAY_TASK_ID'])]
            folder.mkdir(exist_ok=True)
            write(folder/'FAILED.json', {'error':traceback.format_exc()})
            raise
