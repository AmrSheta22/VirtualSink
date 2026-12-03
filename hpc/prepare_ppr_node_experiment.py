"""File-only experiment payload assembly; does not run the model."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def prepare(build):
    study=build/'study';plan=json.loads((study/'canonical-protocol.json').read_text())
    expected=json.loads((study/'source-sha256.json').read_text())
    release=study/'release';release.mkdir(exist_ok=True)
    with tarfile.open(study/'release.tar.gz') as source:
        for member in source.getmembers():
            if not member.isfile() or member.name not in expected:raise ValueError('unexpected source member')
            if hashlib.sha256(source.extractfile(member).read()).hexdigest()!=expected[member.name]:raise ValueError('source changed')
            target=release/member.name;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(source.extractfile(member).read());target.chmod(member.mode)
    for name,digest in plan['parent_hashes'].items():
        if sha(study/'evidence/readout'/name)!=digest:raise ValueError('input changed: '+name)
    for name,entry in plan['asset_files'].items():
        if sha(Path(entry['path']))!=entry['sha256']:raise ValueError('tensor/config changed: '+name)
    output=build/'experiment.tar'
    if output.exists():raise FileExistsError(output)
    with tarfile.open(output,'w') as archive:
        archive.add(study,arcname='study')
        for name,entry in plan['asset_files'].items():archive.add(Path(entry['path']).resolve(),arcname='study/assets/'+name,recursive=False)
    result=dict(path=str(output),bytes=output.stat().st_size,sha256=sha(output),
                canonical_protocol_sha256=sha(study/'canonical-protocol.json'),source_archive_sha256=sha(study/'release.tar.gz'))
    output.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print('EXPERIMENT_BUNDLE_COMPLETE',json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--build',type=Path,required=True);prepare(p.parse_args().build)
