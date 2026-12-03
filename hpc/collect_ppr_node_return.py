"""Retrieve the verified node-return artifact after its Slurm job has ended."""
import hashlib
import json
from pathlib import Path
import tarfile

from deploy_ppr_node_local import LOCAL,BUILD,connection


def collect():
    job=int((LOCAL/'jobs.tsv').read_text().split()[1]);c=connection()
    try:
        with c.open_sftp() as s:
            s.get_channel().settimeout(60)
            try:raw=s.open(BUILD+f'/returned-{job}.json').read()
            except FileNotFoundError:
                print('NODE_RESULTS_NOT_RETURNED_YET',job);return
            manifest=json.loads(raw);path=LOCAL/'node-evidence.tar.gz';tmp=path.with_suffix('.download')
            s.get(manifest['path'],str(tmp),prefetch=True,max_concurrent_prefetch_requests=32)
            if hashlib.sha256(tmp.read_bytes()).hexdigest()!=manifest['sha256']:raise ValueError('returned archive changed')
            tmp.replace(path);(LOCAL/'returned-evidence.json').write_text(json.dumps(manifest,indent=2)+'\n')
            target=LOCAL/'node-results';target.mkdir(exist_ok=True)
            with tarfile.open(path) as archive:
                for member in archive.getmembers():
                    if member.issym() or member.islnk() or Path(member.name).is_absolute() or '..' in Path(member.name).parts:
                        raise ValueError('unsafe evidence member')
                archive.extractall(target)
            print('VERIFIED_NODE_EVIDENCE_COLLECTED',json.dumps(manifest))
    finally:c.close()


if __name__=='__main__':collect()
