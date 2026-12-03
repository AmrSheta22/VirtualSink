"""Create explicit, separately frozen SmolLM siblings of the proven Qwen drivers."""
import json
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
MODELS={'36':('HuggingFaceTB/SmolLM2-360M','f8027fd0eaeea54caa13c31d31b9fdc459c38b49'),'17':('HuggingFaceTB/SmolLM2-1.7B','effd688a12921b4cc83e3312b6feb579f70f9c71')}
def replace(text,a,b):
    assert a in text,a
    return text.replace(a,b)
def build(out):
    out=Path(out);(out/'hpc').mkdir(parents=True,exist_ok=True);(out/'tests').mkdir(exist_ok=True)
    result={}
    def emit(name,text):
        path=out/name;path.write_text(text,encoding='utf-8',newline='\n');result[name]=text
    def source(name):return (REPO/'hpc'/name).read_text()
    plan=source('qwen_mixture_scale_plan.py').replace("SIZES=['05','15']","SIZES=['36','17']").replace("f'qwen{size}","f'smol{size}")
    start=plan.index('MODELS=');end=plan.index('\n\ndef cases',start)
    plan=plan[:start]+'MODELS='+repr(MODELS)+plan[end:]
    plan=replace(plan,'def factor(step):return .5*(1+math.cos(math.pi*min(step,STEPS)/STEPS))','WARMUP=100\ndef factor(step):\n    return (step+1)/WARMUP if step<WARMUP else .5*(1+math.cos(math.pi*(min(step,STEPS)-WARMUP)/(STEPS-WARMUP)))')
    plan=plan.replace('no warmup','100-step warmup');emit('hpc/smol_mixture_plan.py',plan)
    prep=source('prepare_qwen_mixture_scale.py').replace('from qwen_mixture_scale_plan','from smol_mixture_plan')
    prep=replace(prep,"path=BASE/'phase3-k80-20260909/hf-cache/hub'/('models--'+repo.replace('/','--'))/'snapshots'/rev","path=root/'models'/size")
    prep=prep.replace("models['05']","models['36']").replace("models['15']","models['17']").replace("configs['05']","configs['36']").replace("configs['15']","configs['17']")
    a=prep.index('    documents={');b=prep.index('    for phase in',prep.index('    assert not wanted',a))
    prep=prep[:a]+'''    documents={'dev':[],'test':[]};heldout=[];heldhash=set();raw_docs={'dev':{},'test':{}}
    qwen=json.loads((BASE/'qwen-kv-mixture-scale-20261124-v3/prepared.json').read_text())
    for phase in ['dev','test']:
        for row in qwen['books'][phase]:
            text=Path(row['raw_path']).read_text();assert canonical(text)==row['canonical_sha256']
            raw_docs[phase][row['key']]=(row,text)
'''+prep[b:]
    prep=prep.replace("np.memmap(p,dtype='<i8',mode='r')","np.fromfile(p,dtype='<i8')").replace("np.memmap(path,dtype='<i8',mode='w+',shape=(8193*BLOCK,))","np.empty(8193*BLOCK,dtype='<i8')").replace("out.flush();del out;check=np.memmap(path,dtype='<i8',mode='r')","out.tofile(path);del out;check=np.fromfile(path,dtype='<i8')")
    prep=prep.replace('PREPARED_QWEN_SHARED','PREPARED_SMOLLM_SHARED');emit('hpc/prepare_smol_mixture.py',prep)
    runner=source('run_qwen_mixture_scale.py').replace('from qwen_mixture_scale_plan','from smol_mixture_plan').replace('from prepare_qwen_mixture_scale','from prepare_smol_mixture').replace('import qwen_mixture_allocation','import smol_mixture_allocation').replace("f'qwen{size}","f'smol{size}")
    runner=replace(runner,"assert [g['lr'] for g in optimizer.param_groups]==[case['key_rate'],case['value_rate']]","assert [g['lr'] for g in optimizer.param_groups]==[case['key_rate']*factor(0),case['value_rate']*factor(0)]")
    runner=runner.replace("'no_warmup':True","'warmup_steps':100").replace('comparison with no warmup','comparison with 100-step warmup').replace('new no-warmup mixture','new warmup mixture')
    runner=runner.replace("p.add_argument('--phase',choices=['train','dev','test'])","p.add_argument('--phase',choices=['gate','train','dev','test'])")
    emit('hpc/run_smol_mixture.py',runner)
    audit=source('audit_qwen_mixture_scale.py').replace('from qwen_mixture_scale_plan','from smol_mixture_plan').replace('from run_qwen_mixture_scale','from run_smol_mixture').replace("f'qwen{size}","f'smol{size}")
    audit=replace(audit,"rows[0]['used_lr']=={'keys':c['key_rate'],'values':c['value_rate']}","rows[0]['used_lr']=={'keys':c['key_rate']*factor(0),'values':c['value_rate']*factor(0)}")
    emit('hpc/audit_smol_mixture.py',audit)
    continuation=source('qwen_continuation_plan.py').replace("SIZES=['05','15']","SIZES=['36','17']")
    a=continuation.index('def cases():');b=continuation.index('\ndef factor',a)
    continuation=continuation[:a]+'''def cases():
    import json,os
    from pathlib import Path
    selected=json.loads((Path(os.environ['SMOL_PARENT_ROOT'])/'selection.json').read_text())['chosen']
    return [dict(size=size,seed=seed,label=f'smol{size}-continue-{seed}',parent_label=f'smol{size}-{selected[size]}-{seed}') for size in SIZES for seed in SEEDS]
'''+continuation[b:]
    continuation=replace(continuation,'def factor(step):return FLOOR_RATIO+(1-FLOOR_RATIO)*.5*(1+math.cos(math.pi*min(max(step,0),EXTRA_STEPS)/EXTRA_STEPS))','def factor(step):\n    return (step+1)/100 if step<100 else FLOOR_RATIO+(1-FLOOR_RATIO)*.5*(1+math.cos(math.pi*(min(step,EXTRA_STEPS)-100)/(EXTRA_STEPS-100)))')
    emit('hpc/smol_continuation_plan.py',continuation)
    runner=source('run_qwen_continuation.py').replace('import run_qwen_mixture_scale as prior','import run_smol_mixture as prior').replace('from qwen_continuation_plan','from smol_continuation_plan').replace('import qwen_continuation_allocation','import smol_continuation_allocation')
    runner=replace(runner,"ck['identity']['case']['rate']=='x3'","ck['identity']['case']['label']==case['parent_label']")
    runner=replace(runner,"g['lr']==PEAK[g['name']]","g['lr']==PEAK[g['name']]*factor(0)")
    runner=runner.replace('freshcosine1.0to0.1;noWarmup;K3e-5/V3e-4','warmup100;cosine1.0to0.1;K3e-5/V3e-4')
    emit('hpc/run_smol_continuation.py',runner)
    audit=source('audit_qwen_continuation.py').replace('from qwen_continuation_plan','from smol_continuation_plan').replace('from run_qwen_continuation','from run_smol_continuation')
    emit('hpc/audit_smol_continuation.py',audit)
    emit('tests/test_smol_warmup.py','''import io,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
from smol_mixture_plan import factor,cases
from smol_continuation_plan import factor as extension_factor,restart_optimizer
def test_warmup_schedule_and_pairs():
 assert factor(0)==.01 and factor(99)==1 and factor(100)==1 and factor(4096)==0
 assert extension_factor(0)==.01 and extension_factor(99)==1 and extension_factor(100)==1 and abs(extension_factor(1024)-.1)<1e-15
 for i in range(4):
  a,b=cases()[2*i:2*i+2];assert a['size']==b['size'] and a['rate']==b['rate'] and [a['seed'],b['seed']]==[1729,1730]
def test_warmup_and_adam_resume():
 def setup():
  p=torch.nn.Parameter(torch.tensor([.5,-.25]));o=torch.optim.AdamW([{'params':[p],'lr':.01,'name':'values'}],weight_decay=0.,foreach=False);s=torch.optim.lr_scheduler.LambdaLR(o,factor);return p,o,s
 def update(p,o,s):o.zero_grad();p.square().sum().backward();o.step();s.step()
 p,o,s=setup();assert o.param_groups[0]['lr']==.0001;update(p,o,s)
 blob=io.BytesIO();torch.save({'p':p.detach(),'o':o.state_dict(),'s':s.state_dict()},blob);blob.seek(0);ck=torch.load(blob)
 q,oo,ss=setup()
 with torch.no_grad():q.copy_(ck['p'])
 oo.load_state_dict(ck['o']);ss.load_state_dict(ck['s']);update(p,o,s);update(q,oo,ss)
 assert torch.equal(p,q) and s.state_dict()==ss.state_dict()
 saved=o.state_dict();mom=o.state[p]['exp_avg'].clone();restart_optimizer(o,saved)
 assert torch.equal(o.state[p]['exp_avg'],mom) and int(o.state[p]['step'])==2 and abs(o.param_groups[0]['lr']-3e-6)<1e-18
''')
    return result
if __name__=='__main__':
    import sys
    build(sys.argv[1])
