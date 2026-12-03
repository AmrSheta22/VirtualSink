"""Verify downloaded completed measurements and render descriptive figures.

Read-only with respect to the frozen experiment and its canonical reports. This
client check does not rerun inference or independently certify SDPA outputs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import tarfile

import numpy as np

from ppr_answer_readout import answer_line, normalize_answer, strict_normalize
from ppr_checkpoint_sink_factorial import contrast


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):
    repository = Path(__file__).resolve().parents[1]
    parent = repository / 'artifacts/ppr-clean-readout-20261106-r1'
    factorial = repository / 'artifacts/ppr-checkpoint-sink-factorial-20261108-r1'
    plan = json.loads((root / 'protocol.json').read_text())
    done = json.loads((root / 'results/complete.json').read_text())
    report = json.loads((root / 'REPORT.json').read_text())
    assert done['complete'] and report['complete']
    for key, name in [('scores_sha256', 'results/scores.jsonl'),
                      ('protocol_sha256', 'protocol.json'),
                      ('source_sha256', 'source-sha256.json')]:
        assert digest(root / name) == done[key], name
    assert digest(parent / 'development.json') == plan['parent_hashes']['development.json']
    assert digest(parent / 'tokenizer.json') == plan['parent_hashes']['tokenizer.json']
    assert digest(factorial / 'results/scores.jsonl') == plan['factorial_hashes']['results/scores.jsonl']
    for base, source in [(parent, 'hpc/ppr_answer_readout.py'),
                         (factorial, 'hpc/ppr_checkpoint_sink_factorial.py')]:
        manifest = json.loads((base / 'source-sha256.json').read_text())
        assert digest(repository / source) == manifest[source], source
    with tarfile.open(root / 'release.tar.gz') as archive:
        for name, expected in json.loads((root / 'source-sha256.json').read_text()).items():
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest() == expected, name

    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(parent / 'tokenizer.json'))
    eos = {tokenizer.token_to_id(t) for t in ('<|endoftext|>', '<|im_end|>')}
    units = {u['id']: u for u in json.loads((parent / 'development.json').read_text())['units']}
    baseline = [json.loads(line) for line in (factorial / 'results/scores.jsonl').read_text().splitlines()]
    old = {(r['background'], r['label'], r['policy'], r['arm']): r for r in baseline}
    cases = {(r['background'], r['label'], r['policy']) for r in baseline if r['arm'] == 'uptrained_on'}
    rows = [json.loads(line) for line in (root / 'results/scores.jsonl').read_text().splitlines()]
    modes = ('clamped', 'zero_value', 'absolute', 'off')
    assert len(rows) == 192
    assert {(r['mode'], r['background'], r['label'], r['policy']) for r in rows} == {
        (mode, *case) for mode in modes for case in cases}
    mass_layers = {}; layer0 = {}; maximum_replay_delta = 0.; verified_queries = 0
    for row in rows:
        unit = units[row['background']]
        cell = next(c for c in unit['cells'] if c['id'] == row['cell'])
        assert row['target_text'] == unit['answer_texts'][row['label']]
        original = old[(row['background'], row['label'], row['policy'], 'uptrained_on')]
        assert row['input_sha256'] == original['input_sha256']
        ids = row['generated_ids']
        raw = tokenizer.decode(ids[:-1] if ids[-1] in eos else ids, skip_special_tokens=False)
        assert raw == row['raw_generated_text']
        answer, ended, reason = answer_line(raw, ended=ids[-1] in eos)
        assert answer == row['generated_text'] and row['truncated'] == (not ended)
        assert row['generated_correct'] == (normalize_answer(answer) == normalize_answer(row['target_text']))
        assert row['strict_generated_correct'] == (strict_normalize(answer) == strict_normalize(row['target_text']))
        assert row['forced_choice_correct'] == (np.argmax(row['candidate_logps']) == row['label'])
        assert np.isclose(row['answer_nll'], -row['candidate_logps'][row['label']], atol=1e-9, rtol=0)
        assert np.isclose(row['answer_token_nll'], row['answer_nll'] / len(unit['answer_tokens'][row['label']]), atol=1e-9, rtol=0)
        if row['mode'] in ('clamped', 'off'):
            reference = old[(row['background'], row['label'], row['policy'],
                             'uptrained_on' if row['mode'] == 'clamped' else 'uptrained_off')]
            assert ids == reference['generated_ids'], 'baseline generation changed'
            delta = max(abs(a-b) for a, b in zip(row['candidate_logps'], reference['candidate_logps']))
            maximum_replay_delta = max(maximum_replay_delta, delta)
            assert np.isclose(delta, row['replay']['max_candidate_logp_delta'], atol=1e-12, rtol=0)
        trace_path = root / row['trace_file']
        assert digest(trace_path) == row['trace_sha256']
        with np.load(trace_path, allow_pickle=False) as trace:
            for name in trace.files:
                assert np.isfinite(trace[name]).all(), (trace_path, name)
            question = trace['phases'] == 0
            assert np.array_equal(trace['positions'][question], np.arange(cell['query_start'], cell['length']))
            assert np.array_equal(trace['positions'][~question], np.arange(cell['length'], cell['length'] + len(ids)-1))
            assert trace['sink_mass'].shape == (24, 14, cell['length']-cell['query_start']+len(ids)-1)
            assert np.allclose(trace['sink_mass'] + trace['real_mass'], 1, atol=1e-6, rtol=0)
            if row['mode'] == 'off':
                assert not trace['sink_mass'].any()
            if row['mode'] in ('off', 'zero_value'):
                assert not trace['injection_norm'].any()
            last = np.flatnonzero(question)[-1]
            for metric, expected in row['measurement']['last_question'].items():
                assert np.isclose(float(trace[metric][:, :, last].mean()), expected, atol=1e-7, rtol=0), metric
            if row['mode'] in ('clamped', 'zero_value'):
                layer0[(row['background'], row['label'], row['policy'], row['mode'])] = trace['sink_mass'][0][:, question].copy()
            if row['policy'] == 'full_attention':
                mass_layers.setdefault((row['mode'], row['family']), []).append(trace['sink_mass'][:, :, last].mean(1))
            verified_queries += len(trace['positions'])
    maximum_layer0_delta = max(float(np.abs(v-layer0[(b, label, p, 'zero_value')]).max())
        for (b, label, p, mode), v in layer0.items() if mode == 'clamped')
    assert maximum_layer0_delta == report['layer0_clamped_zero_value_max_mass_delta']
    primary = contrast(rows, {'zero_value': 1, 'clamped': -1}, 'answer_nll', 'full_attention')
    assert primary == report['primary_far_zero_value_minus_clamped_nll']
    verification = dict(complete=True, rows=192, backgrounds=12, traced_queries_per_layer=verified_queries,
        all_trace_hashes_verified=True, source_archive_hashes_verified=True,
        raw_answers_and_NLL_recomputed=True, primary_contrast_reproduced=True,
        max_archived_candidate_logp_delta=maximum_replay_delta,
        layer0_clamped_zero_value_max_mass_delta=maximum_layer0_delta,
        scope='Client verifies saved evidence; actual SDPA reconstruction is an execution-time measurement, not independently rerun here.')
    (root / 'CLIENT-VERIFICATION.json').write_text(json.dumps(verification, indent=2)+'\n')
    plot(root, rows, mass_layers, modes)
    print(json.dumps(verification, indent=2))


def plot(root, rows, mass_layers, modes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    families = ('color_bridge', 'phrase_bridge', 'code_lookup')
    labels = ('Original sinks', 'Zero values', 'Unclamped position', 'Sinks off')
    colors = ('#ad343e', '#12756b', '#5069b1', '#555555')
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for column, family in enumerate(families):
        for mode, label, color in zip(modes, labels, colors):
            axes[0, column].plot(np.arange(1, 25), 100*np.stack(mass_layers[(mode, family)]).mean(0), label=label, color=color)
        axes[0, column].set(title=family.replace('_', ' ').title(), xlabel='Layer', ylabel='Sink attention mass (%)', xticks=(1, 8, 16, 24), ylim=(0, 100))
        for index, (mode, color) in enumerate(zip(modes, colors)):
            subset = [r for r in rows if r['mode'] == mode and r['policy'] == 'full_attention' and r['family'] == family]
            backgrounds = sorted({r['background'] for r in subset})
            values = [statistics.mean(r['answer_nll'] for r in subset if r['background'] == b) for b in backgrounds]
            axes[1, column].scatter(np.full(4, index)+np.linspace(-.09, .09, 4), values, color=color, alpha=.65, s=26)
            axes[1, column].hlines(statistics.mean(values), index-.22, index+.22, color=color, lw=3)
        axes[1, column].set(xlabel='Live intervention', ylabel='Gold answer sequence NLL', xticks=range(4), xticklabels=('Original', 'Zero V', 'Position', 'Off'))
        axes[1, column].grid(axis='y', alpha=.2)
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle('Frozen-sink diagnostic: far evidence, full attention\nMass: final question token, averaged within examples; NLL dots: 4 backgrounds per task, one checkpoint', fontsize=12)
    fig.savefig(root / 'MECHANISM.png', dpi=180)
    fig.savefig(root / 'MECHANISM.pdf')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    verify(parser.parse_args().root)
