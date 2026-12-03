"""Node-local execution relocation, using only the node's system Python stdlib.

Scientific source and tensor files stay byte-identical. Only runtime linker
search paths, venv activation metadata and protocol file locations are derived.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import time


def sha(path):
    result=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):result.update(chunk)
    return result.hexdigest()


def elf_sections(path):
    """Hash compiled instructions/constants before and after linker relocation."""
    with path.open('rb') as f:
        header=f.read(64)
        if header[:6]!=b'\x7fELF\x02\x01':return {}
        offset=struct.unpack_from('<Q',header,40)[0]
        size,count,names_index=struct.unpack_from('<HHH',header,58)
        f.seek(offset);table=f.read(size*count)
        names_header=table[names_index*size:(names_index+1)*size]
        names_offset,names_size=struct.unpack_from('<QQ',names_header,24)
        f.seek(names_offset);names=f.read(names_size);result={}
        for i in range(count):
            h=table[i*size:(i+1)*size];start=struct.unpack_from('<I',h)[0]
            name=names[start:names.find(b'\0',start)].decode(errors='replace')
            if name not in ('.text','.rodata'):continue
            position,length=struct.unpack_from('<QQ',h,24);f.seek(position)
            result[name]=hashlib.sha256(f.read(length)).hexdigest()
        return result


def relocate(stage):
    runtime=stage/'runtime';manifest=json.loads((runtime/'runtime-manifest.json').read_text())
    roots=manifest['roots'];mapping=sorted(roots.items(),key=lambda item:len(item[0]),reverse=True)
    def translate(value):
        if value.startswith('/'):value=os.path.normpath(value)
        for origin,target in mapping:
            if value==origin or value.startswith(origin+'/'):
                return runtime/target/value[len(origin):].lstrip('/')
        return None
    symlinks=[];elfs=[];pth_changes=[]
    for directory,dirs,names in os.walk(runtime,followlinks=False):
        for name in dirs+names:
            path=Path(directory)/name
            if path.is_symlink():
                target=os.readlink(path)
                if target.startswith('/cluster/'):
                    translated=translate(target)
                    if translated is None:raise ValueError('unmapped runtime symlink: '+str(path)+' -> '+target)
                    replacement=os.path.relpath(translated,path.parent);path.unlink();path.symlink_to(replacement)
                    symlinks.append(dict(path=str(path.relative_to(stage)),original=target,replacement=replacement))
                continue
            if not path.is_file():continue
            if path.suffix=='.pth':
                text=path.read_text()
                if '/cluster/' in text:raise ValueError('unmapped absolute Python startup path: '+str(path))
            if '.so' not in name and '/bin/' not in str(path):continue
            with path.open('rb') as f:magic=f.read(4)
            if magic==b'\x7fELF':elfs.append(path)
    patcher=runtime/'tools/patchelf';patches=[]
    for path in elfs:
        proc=subprocess.run([str(patcher),'--print-rpath',str(path)],capture_output=True,text=True)
        if proc.returncode:continue
        original=proc.stdout.strip()
        needed=subprocess.run([str(patcher),'--print-needed',str(path)],capture_output=True,text=True,check=True).stdout.splitlines()
        if '/cluster/' not in original and not any(x.startswith('/cluster/') for x in needed):continue
        before=elf_sections(path);before_file=sha(path);new=[]
        for item in original.split(':'):
            if not item:continue
            if item.startswith('/cluster/'):
                target=translate(item)
                if target is not None:new.append('$ORIGIN/'+os.path.relpath(target,path.parent))
            else:new.append(item)
        for library in needed:
            if not library.startswith('/cluster/'):continue
            target=translate(library)
            if target is None:raise ValueError('unmapped required library '+library)
            subprocess.run([str(patcher),'--replace-needed',library,target.name,str(path)],check=True)
            new.append('$ORIGIN/'+os.path.relpath(target.parent,path.parent))
        subprocess.run([str(patcher),'--set-rpath',':'.join(dict.fromkeys(new)),str(path)],check=True)
        after=elf_sections(path)
        if before!=after:raise ValueError('compiled code/constants changed during relocation: '+str(path))
        patches.append(dict(path=str(path.relative_to(stage)),original_rpath=original,
            relocated_rpath=':'.join(dict.fromkeys(new)),original_sha256=before_file,relocated_sha256=sha(path),
            compiled_sections_unchanged=True,sections=before))
    # The exact package trees are extracted into fresh, genuine local venvs.
    # Python3.9 uses the node's /usr base. The complete Python3.12 base is staged.
    subprocess.run(['/usr/bin/python3.9','-m','venv','--without-pip',str(runtime/'gpu-env')],check=True)
    env=dict(os.environ,PYTHONHOME=str(runtime/'cpu-base'))
    env.pop('PYTHONPATH',None);env.pop('LD_LIBRARY_PATH',None)
    subprocess.run([str(runtime/'cpu-base/bin/python3.12'),'-m','venv','--without-pip',str(runtime/'cpu-env')],env=env,check=True)
    study=stage/'study';canonical=json.loads((study/'canonical-protocol.json').read_text());plan=copy.deepcopy(canonical)
    plan['parent_root']=str(study/'evidence/readout')
    for name,item in plan['asset_files'].items():item['path']=str(study/'assets'/name)
    allocation_start=float((stage/'allocation-start').read_text())
    remaining=max(0,int(canonical['total_allocation_cap_seconds']-(time.time()-allocation_start)-300))
    plan['gpu_budget_seconds']=min(canonical['gpu_budget_seconds'],remaining)
    plan['execution_relocation']=dict(canonical_protocol_sha256=sha(study/'canonical-protocol.json'),
        node_stage=str(stage),changed_fields=['parent_root','asset_files.*.path','gpu_budget_seconds (reduced only)','execution_relocation'],
        scientific_source_and_tensors_unchanged=True)
    # Only these path fields may differ from the canonical registered protocol.
    restored=copy.deepcopy(plan);restored.pop('execution_relocation')
    restored['parent_root']=canonical['parent_root']
    if plan['gpu_budget_seconds']>canonical['gpu_budget_seconds']:raise ValueError('compute budget increased')
    restored['gpu_budget_seconds']=canonical['gpu_budget_seconds']
    for name,item in restored['asset_files'].items():item['path']=canonical['asset_files'][name]['path']
    if restored!=canonical:raise ValueError('non-location protocol change')
    (study/'protocol.json').write_text(json.dumps(plan,indent=2)+'\n')
    result=dict(complete=True,symlinks=symlinks,elf_linker_relocations=patches,
        compiled_sections_unchanged=True,canonical_protocol_sha256=sha(study/'canonical-protocol.json'),
        execution_protocol_sha256=sha(study/'protocol.json'),runtime_roots=roots)
    (study/'NODE-RELOCATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print('NODE_RELOCATION_COMPLETE',len(patches),'linker paths; compiled sections unchanged',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,required=True);relocate(p.parse_args().stage)
