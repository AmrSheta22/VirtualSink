"""File-only runtime packaging on the login host; no model forward is run."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile

ROOTS={
    'gpu-env/lib/python3.9/site-packages':'/cluster/users/alex116u1/data/VirtualSink/venv-ppr-reader201/lib/python3.9/site-packages',
    'cpu-env/lib/python3.12/site-packages':'/cluster/users/alex116u1/data/VirtualSink/venv/lib/python3.12/site-packages',
    'cpu-base':'/cluster/eb/software/Python/3.12.3-GCCcore-13.3.0',
    'cpu-libs':'/cluster/users/alex116u1/data/VirtualSink/experiments/ppr-swa-reader-20261110-bibalex-r1/preparation/cpu-libs',
}


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def files(root):
    for directory,dirs,names in os.walk(root,followlinks=False):
        dirs[:]=[d for d in dirs if d!='__pycache__']
        for name in dirs+names:
            p=Path(directory)/name
            if p.is_symlink() or p.is_file() and not name.endswith(('.pyc','.pyo')):yield p


def prepare(output,patchelf):
    if output.exists():raise FileExistsError('runtime bundle already exists')
    roots={name:Path(path) for name,path in ROOTS.items()};external={};unresolved=[];elfs=[]
    for name,root in roots.items():
        print('SCANNING_RUNTIME',name,flush=True)
        for p in files(root):
            if p.is_symlink():continue
            if '.so' not in p.name and '/bin/' not in str(p):continue
            try:
                with p.open('rb') as f:magic=f.read(4)
            except OSError:continue
            if magic!=b'\x7fELF':continue
            elfs.append(str(p))
            proc=subprocess.run(['/usr/bin/ldd',str(p)],capture_output=True,text=True,timeout=30)
            for line in proc.stdout.splitlines():
                if 'not found' in line:unresolved.append(dict(file=str(p),line=line.strip()))
                match=re.search(r'=>\s+(/cluster/\S+)',line)
                if not match:continue
                target=Path(match.group(1))
                if any(str(target).startswith(str(base)+'/') for base in roots.values()):continue
                external[str(target)]=target
    # ldd includes transitive dependencies. Repeat for the external objects too.
    pending=list(external)
    while pending:
        name=pending.pop();proc=subprocess.run(['/usr/bin/ldd',name],capture_output=True,text=True,timeout=30)
        for line in proc.stdout.splitlines():
            match=re.search(r'=>\s+(/cluster/\S+)',line)
            if not match:continue
            target=match.group(1)
            if target in external or any(target.startswith(str(base)+'/') for base in roots.values()):continue
            external[target]=Path(target);pending.append(target)
    directories=sorted({str(p.parent) for p in external.values()})
    external_dirs={p:'external/'+hashlib.sha256(p.encode()).hexdigest()[:12] for p in directories}
    mapping={str(base):name for name,base in roots.items()};mapping.update(external_dirs)
    manifest=dict(roots=mapping,external_files={name:dict(archive=external_dirs[str(p.parent)]+'/'+p.name,sha256=sha(p))
        for name,p in external.items()},elf_objects=len(elfs),unresolved_optional_dependencies=unresolved,
        source_package_versions=dict(gpu_torch='2.0.1+cu117',cpu_torch='2.6.0+cu124',transformers='4.51.3'),
        scope='File packaging only; no model inference or scientific cases')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(output,'w') as archive:
        for name,root in roots.items():
            print('PACKING_RUNTIME',name,flush=True)
            for p in files(root):
                info=archive.gettarinfo(str(p),arcname='runtime/'+name+'/'+str(p.relative_to(root)))
                if info.isreg():
                    with p.open('rb') as stream:archive.addfile(info,stream)
                else:archive.addfile(info)
        for source,p in external.items():
            archive.add(str(p.resolve()),arcname='runtime/'+manifest['external_files'][source]['archive'],recursive=False)
        archive.add(str(patchelf),arcname='runtime/tools/patchelf',recursive=False)
        raw=json.dumps(manifest,indent=2).encode();info=tarfile.TarInfo('runtime/runtime-manifest.json');info.size=len(raw)
        archive.addfile(info,io.BytesIO(raw))
    result=dict(path=str(output),bytes=output.stat().st_size,sha256=sha(output),manifest=manifest)
    output.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print('RUNTIME_BUNDLE_COMPLETE',json.dumps({k:v for k,v in result.items() if k!='manifest'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--patchelf',type=Path,required=True)
    a=p.parse_args();prepare(a.output,a.patchelf)
