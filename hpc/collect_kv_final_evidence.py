"""Read-only final evidence export; no model loading or campaign writes."""
import argparse,hashlib,json,tarfile
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--kind',choices=['qwen','pythia'],required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    root=a.root;prefix=root/'qwen' if a.kind=='qwen' else root;files={};checks={}
    def add(path,name):
        path=Path(path)
        if path.is_file():files[name]=path
    for name in ['source-sha256.json','data-manifest.json','prepared.json','design.json','recovery-provenance.json','checkpoint-outcomes.json','model.json','initializer.json']:
        add(root/name,name)
    for name in ['statistics.json','selection.json','development-review.json']:
        add(prefix/name,name)
    catalogue=json.loads((root/'source-sha256.json').read_text())
    for name,want in catalogue.items():
        assert digest(root/'release'/name)==want,name
    checks['scientific_sources_verified']=len(catalogue)
    checks['initial_sha256']=digest(prefix/'initial.pt') if (prefix/'initial.pt').exists() else digest(root/'initial.pt')
    checks['checkpoints']={}
    for folder in sorted((prefix/'training').iterdir()):
        if not folder.is_dir():continue
        for name in ['summary.json','oracle.json','identity.json','initial.json','qualification-input.json']:
            add(folder/name,'training/'+folder.name+'/'+name)
        attempts=folder/'qualification-attempts'
        for f in attempts.glob('*.json'):add(f,'training/'+folder.name+'/qualification-attempts/'+f.name)
        checks['checkpoints'][folder.name]=digest(folder/'final.pt')
    for phase in ['dev','test']:
        for complete in (prefix/'results'/phase).glob('*/*/complete.json'):
            folder=complete.parent
            for name in ['complete.json','identity.json','losses.npy']:
                add(folder/name,'results/'+phase+'/'+folder.parent.name+'/'+folder.name+'/'+name)
    if a.kind=='qwen':
        m=json.loads((root/'data-manifest.json').read_text());docs=m['qwen_dev']+m['pg19']+m['scientific']
        for b in docs:
            token=b['tokens']['qwen'];assert digest(token['path'])==token['sha256'];add(token['path'],'tokens/'+b['key']+'.npy')
    else:
        m=json.loads((root/'prepared.json').read_text())
        for phase,docs in m['books'].items():
            for b in docs:add(b['path'],'tokens/'+phase+'/'+b['key']+'.npy')
    assert not a.output.exists()
    import io
    with tarfile.open(a.output,'w:gz',dereference=True) as tar:
        for name,path in files.items():tar.add(path,arcname=name,recursive=False)
        value=json.dumps(checks,indent=2).encode();info=tarfile.TarInfo('export-verification.json');info.size=len(value);tar.addfile(info,io.BytesIO(value))
    print(json.dumps({'archive':str(a.output),'bytes':a.output.stat().st_size,'sha256':digest(a.output),'files':len(files)}),flush=True)


if __name__=='__main__':main()
