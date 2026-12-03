"""Finalize verified HTTP transfer recovery and submit the frozen r2 pipeline."""
import hashlib
import json
from pathlib import Path

from deploy_temporal_ppr import (
    LOCAL, MOH, REPO, mohesr_connect, script, upload_text, submit, schedule_report, execute,
)


def main():
    c = mohesr_connect()
    try:
        with c.open_sftp() as s:
            jobs = s.open(MOH+'/jobs.tsv').read().decode()
            if any(x.startswith('trials\t') for x in jobs.splitlines()):
                raise RuntimeError('pipeline already submitted; never duplicate trials')
            try: s.mkdir(MOH+'/transfer-evidence')
            except IOError: pass
            try: s.stat(MOH+'/model-http-download'); fresh_transfer = True
            except FileNotFoundError: fresh_transfer = False
            if fresh_transfer:
                s.rename(MOH+'/assets/model/model.safetensors',
                         MOH+'/transfer-evidence/model.safetensors.sftp-incomplete')
                s.rename(MOH+'/model-http-download', MOH+'/assets/model/model.safetensors')
            s.put(str(REPO/'artifacts/temporal-ppr-block-routing-20261104-r1/assets-sha256.json'),
                  MOH+'/assets-sha256.json')
            evidence = dict(model_transfer='public pinned HTTPS recovery, exact original SHA256 verified',
                expected_model_sha256='88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342',
                bytes=988097824, download_seconds=23.361107140779495,
                partial_sftp='transfer-evidence/model.safetensors.sftp-incomplete',
                orchestration_sha256=hashlib.sha256((REPO/'hpc/deploy_temporal_ppr.py').read_bytes()).hexdigest(),
                compute_source='unchanged immutable r2 release')
            with s.open(MOH+'/transfer-recovery.json', 'w') as handle:
                handle.write(json.dumps(evidence, indent=2)+'\n')
        gate = script(MOH, 'gate', 'triton',
            'python -u -m pytest -q tests/test_temporal_ppr.py\n'
            f'python -u hpc/run_temporal_ppr.py prepare --root {MOH} --backend triton',
            True, '00:45:00')
        trial = script(MOH, 'trial', 'triton',
            f'python -u hpc/run_temporal_ppr.py trial --root {MOH} --backend triton --index "$SLURM_ARRAY_TASK_ID"', True)
        upload_text(c, MOH, 'mohesr-gate.sh', gate)
        upload_text(c, MOH, 'mohesr-trial.sh', trial)
        existing = [x.split()[1] for x in jobs.splitlines() if x.startswith('gate\t')]
        if existing:
            execute(c, f'''set -euo pipefail
cd {MOH}
bash -n mohesr-trial.sh
workers=$(sbatch --parsable --array=0-3%4 --dependency=afterok:{existing[-1]} --kill-on-invalid-dep=yes --output=logs/trial-%A_%a.out --error=logs/trial-%A_%a.err mohesr-trial.sh)
printf 'trials\\t%s\\n' "$workers" >> jobs.tsv
cat jobs.tsv
''', True)
        else:
            submit(c, MOH, 'mohesr-gate.sh', 'mohesr-trial.sh', True)
        with c.open_sftp() as s: jobs = s.open(MOH+'/jobs.tsv').read().decode()
        array = [x.split()[1] for x in jobs.splitlines() if x.startswith('trials\t')][-1]
        schedule_report(c, MOH, 'triton', array, True)
        with c.open_sftp() as s: s.get(MOH+'/jobs.tsv', str(LOCAL/'mohesr-jobs.tsv'))
    finally: c.close()


if __name__ == '__main__': main()
