"""Read-only diagnostic of completed semantic-writer checkpoints."""
import json,math,time,os
from pathlib import Path
import torch
from virtualsink.uptraining.semantic_training import build,write_episode,memory_for,nll,qa_prompt
from virtualsink.uptraining.semantic_facts import episode
from virtualsink.uptraining.train_recurrent import load_checkpoint,token_losses

ROOT=Path('/cluster/users/alex116u1/data/semantic-memory-qwen05-20261031-r1')
PARENT=Path('/cluster/users/alex116u1/data/block-memory-long-qwen05-20261026-r1')
DEST=Path('/cluster/users/alex116u1/data/semantic-memory-diagnosis-20261031-r1')

def emit(row):
    print(json.dumps(row),flush=True)
    with (DEST/'observations.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')

def train_question(person,relation):
    return dict(employer=f'Where does {person} work?',year=f'In which year did {person} join the lab?',city=f'Which city does {person} live in?')[relation]

def held_question(person,relation):
    return dict(employer=f'Which organization employs {person}?',year=f'When did {person} start working there?',city=f'What is the home city of {person}?')[relation]

@torch.no_grad()
def main():
    assert torch.cuda.is_available() and os.environ.get('SLURM_JOB_ID')
    torch.set_num_threads(4);model,manifest=build(PARENT);saved=load_checkpoint(ROOT/'learned/last.pt');assert saved['step']==384
    model.load_state_dict(saved['model']);del saved;model.cuda().eval();model.checkpointing=False
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(Path(manifest['model_path'])/'tokenizer.json'));encode=lambda t:tokenizer.encode(t,add_special_tokens=False).ids
    started=time.monotonic()
    # Memory representations and read attention for exactly paired source facts.
    for i in range(8):
        states=[]
        for swap in (False,True):
            item=episode('test',i,paraphrase=3,swap=swap);blocks=write_episode(model,encode,item,True);state=model.query_state(blocks);states.append(state)
            q=item['questions'][(i%2)*3];out=model(torch.tensor([encode(qa_prompt(q['question']))],device='cuda'),state,diagnostics=True)
            masses=out.diagnostics[:,:,:,-1,:].mean((0,1,2)).cpu().tolist()
            layerstats=[]
            for j,(writer,layer) in enumerate(zip(model.writers,state.layers)):
                k=layer.memory_key;v=layer.memory_value
                cos=torch.nn.functional.cosine_similarity(v[:,:,0],v[:,:,1],dim=-1).mean().item()
                layerstats.append(dict(layer=j,key_rms=k.square().mean().sqrt().item(),value_rms=v.square().mean().sqrt().item(),slot01_cosine=cos,key_matrix_identity_rms=(writer.key_matrix-torch.eye(writer.key_matrix.shape[-1],device='cuda')).square().mean().sqrt().item()))
            emit(dict(event='representation',document=i,swap=swap,source_tokens=len(encode(item['source'])),slots=state.layers[0].memory_key.shape[2],last_query_role_mass=masses,layers=layerstats))
        relative=[]
        for a,b in zip(states[0].layers,states[1].layers):
            relative.append((a.memory_value-b.memory_value).norm().item()/max(1e-12,a.memory_value.norm().item()))
        emit(dict(event='counterfactual_representation',document=i,mean_relative_value_change=sum(relative)/len(relative)))
    # Separate name OOD, question paraphrase OOD and source paraphrase OOD.
    for mode,split,source_style,held in (('train_like','train',0,False),('names_only','test',0,False),('question_only','train',0,True),('source_only','train',3,False),('all_held_out','test',3,True)):
        for i in range(2):
            for swap in (False,True):
                item=episode(split,i,paraphrase=source_style,swap=swap);state=memory_for(model,encode,item,True)
                for q in item['questions'][(i%2)*3:(i%2)*3+3]:
                    question=(held_question if held else train_question)(q['person'],q['relation']);prompt=qa_prompt(question)
                    for policy in ('memory','full_source'):
                        scores=[nll(model,encode,prompt,a,state,source=item['source'] if policy=='full_source' else None).item() for a in q['candidates']]
                        emit(dict(event='wording_probe',mode=mode,document=i,swap=swap,relation=q['relation'],policy=policy,answer=q['answer'],prediction=q['candidates'][min(range(4),key=lambda k:scores[k])],candidates=q['candidates'],nll=scores))
    # Direct raw-token KV in the unpositioned external memory vs compressed memory.
    for i in range(2):
        for swap in (False,True):
            item=episode('test',i,paraphrase=3,swap=swap);ids=encode(item['source']);chunks=[]
            for start in range(0,len(ids),128):
                features=model.features(torch.tensor([ids[start:start+128]],device='cuda'));chunk=[]
                for k,v in features:
                    pad=(-k.shape[2])%3
                    if pad:k=torch.cat((k,k[:,:,-1:].expand(-1,-1,pad,-1)),2);v=torch.cat((v,v[:,:,-1:].expand(-1,-1,pad,-1)),2)
                    chunk.append((k,v))
                chunks.append(tuple(chunk))
            state=model.query_state(chunks)
            for q in item['questions'][(i%2)*3:(i%2)*3+3]:
                prompt=qa_prompt(q['question'])
                for policy in ('raw_kv_original_bias','raw_kv_zero_bias'):
                    old=[b.role_bias.clone() for b in model.memory]
                    if policy=='raw_kv_zero_bias':
                        for b in model.memory:b.role_bias.zero_()
                    scores=[nll(model,encode,prompt,a,state).item() for a in q['candidates']]
                    for b,value in zip(model.memory,old):b.role_bias.copy_(value)
                    emit(dict(event='raw_kv_probe',document=i,swap=swap,relation=q['relation'],policy=policy,answer=q['answer'],prediction=q['candidates'][min(range(4),key=lambda k:scores[k])],candidates=q['candidates'],nll=scores))
    (DEST/'complete.json').write_text(json.dumps(dict(status='complete',seconds=time.monotonic()-started,checkpoint_step=384,peak_allocated_bytes=torch.cuda.max_memory_allocated())))
    print('DIAGNOSIS_COMPLETE',flush=True)
if __name__=='__main__':main()
