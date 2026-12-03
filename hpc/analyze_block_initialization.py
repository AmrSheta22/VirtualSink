"""Audit complete initialization-sweep losses and summarize held-out attention."""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'artifacts/block-memory-init-qwen05-20261024-r1'
REFERENCE = ROOT / 'artifacts/block-memory-qwen05-20261018-r1'


def audit(arm):
    folder = DEST / arm / 'block'
    result = json.loads((folder / 'result.json').read_text())
    assert result['status'] == 'completed' and result['steps'] == 128
    assert result['tokens'] == 63724 and result['cursor'] == [16, 3072]
    assert result['initial_memory_bias'] == {'bias4': -4., 'bias2': -2.}[arm]
    training = [json.loads(line) for line in (folder / 'train.jsonl').read_text().splitlines()]
    assert [r['step'] for r in training] == list(range(1, 129))
    assert all(math.isfinite(r['ce']) and math.isfinite(r['gradient_norm']) for r in training)
    grouped, mass_sum, count = {}, np.zeros((24, 14, 4)), 0
    with (folder / 'scores.jsonl').open() as source:
        for line in source:
            row = json.loads(line)
            values = row['losses']
            assert len(values) == row['tokens'] and all(math.isfinite(x) and x >= 0 for x in values)
            seq = grouped.setdefault(row['condition'], {}).setdefault(row['document'], [])
            assert row['start'] == len(seq)
            seq.extend(values)
            expected_slots = 3 * (max(0, row['start'] + row['tokens'] - 128) // 128)
            assert row['slots'] == expected_slots
            mass = np.asarray(row['mean_role_mass_by_layer_head'])
            assert mass.shape == (24, 14, 4) and np.isfinite(mass).all()
            assert mass.min() >= 0 and mass.sum(-1).max() <= 1.000001
            np.testing.assert_allclose(mass.mean((0, 1)), row['mean_role_mass'], atol=1e-7, rtol=1e-5)
            if row['condition'] == 'test/enabled':
                mass_sum += mass * row['tokens']
                count += row['tokens']
    manifest = json.loads((DEST / 'data-manifest.json').read_text())
    for condition, docs in grouped.items():
        split = condition.split('/')[0]
        records = manifest['splits'][split]['articles']
        expected = sorted(range(len(records)), key=lambda i: (-records[i]['tokens'], i))[:1 if split == 'validation' else 2]
        assert set(docs) == set(expected)
        for doc, values in docs.items():
            assert len(values) == records[doc]['tokens'] - 1
        regions = [('all', 0, 10**9), ('post_publication', 255, 10**9),
                   ('0-4K', 0, 4096), ('4-8K', 4096, 8192),
                   ('8-12K', 8192, 12288), ('12-16K', 12288, 16384)]
        for name, lo, hi in regions:
            selected = [x for seq in docs.values() for x in seq[lo:hi]]
            actual = result['reports'][condition][name]
            assert len(selected) == actual['tokens']
            assert abs(sum(selected) / len(selected) - actual['ce']) < 1e-10
    assert set(grouped) == set(result['reports'])
    attention = mass_sum / count
    overall = attention.mean((0, 1))
    memory_heads = attention[:, :, 1:].sum(-1)
    summary = dict(test_ce=result['reports']['test/enabled']['all']['ce'],
        validation_ce=result['reports']['validation/enabled']['all']['ce'],
        role_mass_percent=(100 * overall).tolist(), memory_percent=100 * sum(overall[1:]),
        physical_percent=100 * (1 - sum(overall)),
        max_layer_head_memory_percent=100 * memory_heads.max(),
        median_layer_head_memory_percent=100 * np.median(memory_heads),
        conditions={name: row['all']['ce'] for name, row in result['reports'].items()},
        ranges={name: row['ce'] for name, row in result['reports']['test/enabled'].items()},
        per_article={str(doc): dict(tokens=len(v), ce=sum(v) / len(v)) for doc, v in grouped['test/enabled'].items()},
        training_cursor_tokens_match_reference=True)
    return summary, grouped, training


def main():
    report, trajectories, training = {}, {}, {}
    for arm in ('bias4', 'bias2'):
        report[arm], trajectories[arm], training[arm] = audit(arm)
    assert [(r['cursor'], r['tokens']) for r in training['bias4']] == [(r['cursor'], r['tokens']) for r in training['bias2']]
    for arm in ('bias4', 'bias2'):
        assert trajectories[arm]['test/fifo'] == trajectories['bias4']['test/fifo']
    historical = {}
    for arm in ('block', 'null'):
        prior = json.loads((REFERENCE / arm / 'result.json').read_text())
        assert [(r['cursor'], r['tokens']) for r in training['bias4']] == [
            (r['cursor'], r['tokens']) for r in map(json.loads, (REFERENCE / arm / 'train.jsonl').read_text().splitlines())]
        historical[arm] = dict(test_ce=prior['reports']['test/enabled']['all']['ce'],
                              validation_ce=prior['reports']['validation/enabled']['all']['ce'])
        expected = {}
        with (REFERENCE / arm / 'scores.jsonl').open() as source:
            for line in source:
                row = json.loads(line)
                if row['condition'] == 'test/fifo':
                    expected.setdefault(row['document'], []).extend(row['losses'])
        assert expected == trajectories['bias4']['test/fifo']
    output = dict(status='verified', arms=report, historical=historical,
        checks=['all128 updates finite', 'identical token/cursor sequences across new and old arms',
                'all selected articles complete without gaps', 'all region CEs reproduced',
                'FIFO losses identical per token across new and historical arms',
                'per-head attention agrees with saved global means', 'publication slot counts correct'])
    (DEST / 'verified-results.json').write_text(json.dumps(output, indent=2))
    lines = ['# Stronger-initialization final results — 26 October 2026', '',
        'Both jobs completed128 updates over63,724 predictions. Evaluation scored the same two full test articles (30,032 predictions, up to16,350) and one full validation article (14,127 predictions). Backbone frozen, one seed, fixed final checkpoint.', '',
        '| Initialization/control | Test CE | Perplexity | Validation CE | Test content-memory attention |',
        '|---|---:|---:|---:|---:|']
    comparisons = [('Historical null-only', historical['null'], None),
                   ('Historical memory -8', historical['block'], .5854436213125793),
                   ('Memory -4', report['bias4'], report['bias4']['memory_percent']),
                   ('Memory -2', report['bias2'], report['bias2']['memory_percent'])]
    for label, row, usage in comparisons:
        usage_text = f'{usage:.3f}%' if usage is not None else '0%'
        lines.append(f"| {label} | {row['test_ce']:.6f} | {math.exp(row['test_ce']):.3f} | {row['validation_ce']:.6f} | {usage_text} |")
    lines += ['', '| Test intervention | Memory -4 CE | Memory -2 CE |', '|---|---:|---:|']
    for condition in ('enabled', 'no_memory', 'zero_values', 'mean_only', 'importance_only', 'free_only', 'fifo'):
        lines.append(f"| {condition} | {report['bias4']['conditions']['test/'+condition]:.6f} | {report['bias2']['conditions']['test/'+condition]:.6f} |")
    lines += ['', '| Test position | Memory -4 CE | Memory -2 CE |', '|---|---:|---:|']
    for region in ('0-4K', '4-8K', '8-12K', '12-16K'):
        lines.append(f"| {region} | {report['bias4']['ranges'][region]:.6f} | {report['bias2']['ranges'][region]:.6f} |")
    lines += ['', '## Interpretation', '',
        'Bias -4 gives a modest overall improvement over the historical -8 run and trained null control. Its own no-memory and zero-value interventions worsen loss, supporting a useful content-memory contribution in this checkpoint. Importance-only is better than all three roles together on test, but this is a post-hoc intervention result and needs independent confirmation.', '',
        'Bias -2 increases attention usage but worsens test and validation CE. Disabling its memory reads improves CE. Zeroing values while keeping memory logits is especially harmful: memory content compensates for some of the attention diverted from physical tokens, so this result cannot be read as evidence that every memory value is harmful.', '',
        'Stronger initialization affects both stored compression trajectories and learned null/read parameters. Full-article interventions recompute the entire causal trajectory, not a single isolated read. Attention mass alone is not memory quality. -4 is the better tested initialization in this pilot; this is not a multi-seed or broad-document quality claim. The12–16K tail must be inspected separately rather than assuming an aggregate improvement implies long-context superiority.', '',
        '## Verification', '', *['- ' + check + '.' for check in output['checks']], '',
        'Original -8 and null-only results are historical references; neither was retrained. Source snapshots, logs, profiles, per-token scores and machine-readable verification are preserved in this artifact directory.']
    (DEST / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
