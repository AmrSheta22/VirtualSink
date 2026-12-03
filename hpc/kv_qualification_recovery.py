"""Evaluation-only recovery: retain failed qualification, continue eligible cells.

Imports the immutable original scientific release; never trains or qualifies.
"""
import argparse, datetime, hashlib, json, os, subprocess, sys
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def classify(folder, expected_failure=None):
    """Only an explicitly pinned scientific failure is skippable, never missing work."""
    folder = Path(folder)
    digest = sha(folder/'final.pt')
    if expected_failure is not None:
        assert digest == expected_failure['checkpoint_sha256']
        assert not (folder/'summary.json').exists()
        attempts = [json.loads(p.read_text()) for p in (folder/'qualification-attempts').glob('*.json')]
        assert expected_failure in attempts and expected_failure['status'] == 'failed'
        assert 'Tensor-likes are not close' in expected_failure['error']
        return {'qualified': False, 'status': 'FAILED_CACHED_ORACLE',
                'checkpoint_sha256': digest, 'original_failure': expected_failure}
    summary = json.loads((folder/'summary.json').read_text())
    oracle = json.loads((folder/'oracle.json').read_text())
    assert summary['final_sha256'] == digest and oracle['cached_oracle_passed'] is True
    return {'qualified': True, 'status': 'QUALIFIED', 'checkpoint_sha256': digest,
            'summary': summary, 'oracle': oracle}


def modules(root):
    sys.path[:0] = [str(root/'allocation'), str(root/'release/hpc'), str(root/'release/src')]
    import entry as allocation
    allocation.check_adapter()
    import run_kv_model_scale as extension
    extension.bind(root)
    m = extension.experiment
    m.verify_sources(root)
    m.torch.set_num_threads(4)
    from kv_storage_guard import install
    install(root, m)
    return m, allocation


def current_outcomes(root, provenance):
    return {case['label']: classify(root/'training'/case['label'],
            provenance['pinned_failures'].get(case['label']))
            for case in json.loads((root/'design.json').read_text())['cases']}


def prepare(root, provenance, m):
    parent = Path(provenance['parent'])
    outcomes = current_outcomes(root, provenance)
    assert len(outcomes) == 8 and sum(v['qualified'] for v in outcomes.values()) == 7
    reuse, invalid = [], []
    for policy in ['natural', 'frozen'] + [p for p,v in outcomes.items() if v['qualified']]:
        for index, book in enumerate(m.documents(root, 'dev')):
            old = parent/'results/dev'/policy/book['key']
            if not (old/'complete.json').exists():
                continue
            # Invalid historical cells are preserved and recomputed in fresh folders.
            try:
                m.checked(parent, 'dev', policy, index)
            except (AssertionError, FileNotFoundError, ValueError) as error:
                invalid.append({'path': str(old), 'error': repr(error)})
                continue
            target = root/'results/dev'/policy/book['key']
            target.parent.mkdir(parents=True, exist_ok=True)
            assert not target.exists()
            target.symlink_to(old, target_is_directory=True)
            m.checked(root, 'dev', policy, index)
            reuse.append(str(old))
    write(root/'checkpoint-outcomes.json', outcomes)
    write(root/'recovery-verification.json', {'verified_reused_cells': reuse,
          'invalid_preserved_cells': invalid, 'outcomes': outcomes,
          'scientific_source_unchanged': True, 'original_study_all_gates_passed': False})
    print('RECOVERY_PREPARED', len(reuse), 'reused; seven qualified endpoints', flush=True)


def review(root, m, outcomes, eligible):
    assert not list((root/'results/test').glob('*/*/complete.json'))
    for policy in eligible:
        for index in range(len(m.documents(root, 'dev'))):
            m.checked(root, 'dev', policy, index)
    write(root/'development-review.json', {
        'review_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'outcomes': outcomes, 'policies': eligible,
        'selection': 'NONE: all seven qualified prespecified endpoints retained; failed eighth remains failed.',
        'original_study_all_gates_passed': False, 'full_factorial_estimable': False,
        'source_sha256': sha(root/'source-sha256.json'), 'prepared_sha256': sha(root/'prepared.json')})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['prepare', 'worker', 'cell', 'review', 'report', 'budget-start', 'budget-finish'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--phase', choices=['dev','test'])
    p.add_argument('--slot', type=int)
    p.add_argument('--index', type=int)
    p.add_argument('--policy')
    a = p.parse_args()
    assert os.environ.get('SLURM_JOB_ID')
    root = a.root
    provenance = json.loads((root/'recovery-provenance.json').read_text())
    assert sha(__file__) == provenance['adapter_sha256']
    m, allocation = modules(root)
    if a.mode in ['budget-start','budget-finish']:
        allocation.budget_record(root, a.phase, finish=a.mode=='budget-finish')
        return
    if a.mode == 'prepare':
        prepare(root, provenance, m)
        return
    outcomes = current_outcomes(root, provenance)
    assert outcomes == json.loads((root/'checkpoint-outcomes.json').read_text())
    original_policies = m.policies()
    eligible = [p for p in original_policies if p in ['natural','frozen'] or outcomes[p]['qualified']]
    assert len(eligible) == 9
    m.policies = lambda: eligible
    def budget(r, phase):
        if not allocation.budget_record(r, phase):
            raise m.BudgetExhausted(phase)
    m.budget = budget
    if a.mode == 'worker':
        index = 2*int(os.environ['SLURM_ARRAY_TASK_ID']) + a.slot
        if index >= len(m.documents(root, a.phase)):
            return
        allocation.gpu_proof(root, f'{a.phase}-doc{index}')
        for policy in eligible:
            if (root/(a.phase+'-BUDGET_EXHAUSTED.json')).exists():
                return
            m.checked(root, a.phase, policy, index) if (root/'results'/a.phase/policy/m.documents(root,a.phase)[index]['key']/'complete.json').exists() else subprocess.run(
                [sys.executable, __file__, 'cell', '--root', str(root), '--phase', a.phase,
                 '--index', str(index), '--policy', policy], check=True)
    elif a.mode == 'cell':
        assert a.policy in eligible
        try:
            m.cell(root, a.phase, a.policy, a.index)
        except m.BudgetExhausted:
            print('PRESPECIFIED_BUDGET_EXHAUSTED', a.phase, flush=True)
    elif a.mode == 'review':
        review(root, m, outcomes, eligible)
    else:
        for policy in eligible:
            for index in range(len(m.documents(root, 'test'))):
                m.checked(root, 'test', policy, index)
        m.report(root)
        result = json.loads((root/'statistics.json').read_text())
        result.update(checkpoint_qualification=outcomes, original_study_all_gates_passed=False,
                      full_factorial_estimable=False, excluded_failed_endpoints=[p for p,v in outcomes.items() if not v['qualified']])
        for key, value in result['controls'].items():
            if key == 'mixture-1024':
                value['non_estimable'] = 'One of two paired seeds failed blocking qualification; no two-seed estimate.'
        write(root/'statistics.json', result)
        (root/'REPORT.md').write_text('# Qualified-endpoint evaluation\n\nOriginal study all gates passed: FALSE. Seven of eight checkpoints qualified. The 4.2M mixture seed1729 remains FAILED_CACHED_ORACLE. Full factorial and contrasts requiring that seed are non-estimable; no tolerance waiver or checkpoint reselection. See statistics.json. Independent final verification required.\n')


if __name__ == '__main__':
    main()
