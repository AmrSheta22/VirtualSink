"""Freeze r3 K80 compatibility recovery; preserve the running r2 A100 pilot."""
import hashlib
import json
import shutil

import deploy_temporal_ppr as deployment


def main():
    original = deployment.LOCAL
    deployment.NAME = 'temporal-ppr-block-routing-20261104-r3'
    deployment.LOCAL = deployment.REPO/'artifacts'/deployment.NAME
    deployment.BIB = '/cluster/users/alex116u1/data/'+deployment.NAME
    # MOH still denotes the unchanged running r2 experiment and canonical KV.
    deployment.freeze()
    if (deployment.LOCAL/'plan.json').read_bytes() != (original/'plan.json').read_bytes():
        raise ValueError('scientific plan changed during portability recovery')
    for name in ['frozen-prefix.pt', 'mohesr-gate-triton.json']:
        shutil.copyfile(original/name, deployment.LOCAL/name)
    deployment.write(deployment.LOCAL/'portability-recovery.json', dict(
        previous_bibalex_root='/cluster/users/alex116u1/data/temporal-ppr-block-routing-20261104-r2',
        previous_gate=227083, reason='PyTorch 1.12 CUDA gather backward uses nondeterministic scatter_add',
        fix='reference-only deterministic incidence-contraction gather backward; no tolerance or equation changes',
        plan_byte_identical=True, a100_root_unchanged=deployment.MOH))
    deployment.bibalex()
    jobs = (deployment.LOCAL/'bibalex-jobs.tsv').read_text()
    array = [x.split()[1] for x in jobs.splitlines() if x.startswith('trials')][-1]
    c = deployment.bibalex_connect()
    try:
        deployment.schedule_report(c, deployment.BIB, 'reference', array)
        with c.open_sftp() as s: s.get(deployment.BIB+'/jobs.tsv', str(deployment.LOCAL/'bibalex-jobs.tsv'))
    finally: c.close()


if __name__ == '__main__': main()
