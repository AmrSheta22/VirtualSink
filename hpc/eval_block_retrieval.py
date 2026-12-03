"""Batched long retrieval evaluation from frozen checkpoints, under Slurm."""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from virtualsink.uptraining.train_recurrent import load_checkpoint
from virtualsink.uptraining.long_retrieval import build_dataset,payload_sha256,score_logits,score_rows
from virtualsink.uptraining.block_long import build_model, verify_files, COMMON


def write_json(path,payload):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2));tmp.replace(path)


def prepare(root,training):
    from tokenizers import Tokenizer
    _,manifest,_=verify_files(training)
    tokenizer=Tokenizer.from_file(str(Path(manifest['model_path'])/'tokenizer.json'))
    dataset=build_dataset(lambda s:tokenizer.encode(s,add_special_tokens=False).ids)
    dataset['sha256']=payload_sha256(dataset)
    write_json(root/'dataset.json',dataset)
    print('DATASET_READY '+json.dumps({k:v for k,v in dataset.items() if k!='blocks'}),flush=True)
    for b in dataset['blocks']:
        print(json.dumps({'block':b['block'],'key':b['key'],'distractors':b['distractors'],
            'prefix_tokens':len(b['prefixes'][0]),'query_tokens':len(b['query']),
            'actual_prediction_distances':b['actual_prediction_distances']}),flush=True)


@torch.no_grad()
def evaluate(root,training,arm):
    dataset=json.loads((root/'dataset.json').read_text()); expected=dataset.pop('sha256')
    assert payload_sha256(dataset)==expected
    _,manifest,_=verify_files(training)
    source_arm=arm if arm in ('null','fifo') else 'block'
    saved=load_checkpoint(training/'runs'/source_arm/'best.pt')
    plan,_,_=verify_files(training)
    assert saved['identity']==dict(arm=source_arm,common=COMMON,data_sha256=plan['data_manifest_sha256'],sources=plan['source_sha256'])
    assert saved['step']==2048
    model=build_model(manifest,COMMON,'cpu')
    model.load_state_dict(saved['model']);del saved
    model.cuda().eval();model.checkpointing=False
    flags=dict(block={},no_memory=dict(read_memory=False),zero_values=dict(zero_memory_values=True),
        virtual_disabled=dict(read_memory=False,read_null=False),null=dict(read_memory=False),
        fifo=dict(read_memory=False,read_null=False))[arm]
    path=root/(arm+'.jsonl');assert not path.exists()
    started=time.monotonic();torch.cuda.reset_peak_memory_stats()
    def tensor(rows):return torch.tensor(rows,device='cuda',dtype=torch.long)
    def advance(tokens,state):
        for start in range(0,tokens.shape[1],256):
            state=model(tokens[:,start:start+256],state,**flags).state
        return state
    def emit(rows):
        with path.open('a') as stream:
            for row in rows:
                row['arm']=arm;stream.write(json.dumps(row)+'\n')
        correct=sum(r['choice_correct'] for r in rows)
        print('PROBE '+json.dumps(dict(arm=arm,control=rows[0]['control'],gap=rows[0]['filler_tokens'],
            blocks=sorted(set(r['block'] for r in rows)),correct=correct,total=len(rows),elapsed=time.monotonic()-started)),flush=True)
    def probe(state,query,blocks,gap,control):
        torch.cuda.synchronize();tick=time.monotonic()
        out=model(query,state,**flags)
        scores=score_logits(model.base.lm_head(out.hidden[:,-1]),dataset['candidate_token_ids'])
        torch.cuda.synchronize()
        emit(score_rows(scores,blocks,dataset,gap,control,time.monotonic()-tick))
    # One block x eight counterfactual labels per batch; branch only queries.
    for offset in range(8):
        blocks=dataset['blocks'][offset:offset+1]
        prefix=tensor([row for b in blocks for row in b['prefixes']])
        background=tensor([b['background'] for b in blocks for _ in range(8)])
        queries=tensor([b['query'] for b in blocks for _ in range(8)])
        facts=tensor([row for b in blocks for row in b['facts']])
        state=advance(prefix,None);previous=0
        for gap in dataset['gaps']:
            if gap>previous:state=advance(background[:,previous:gap],state)
            probe(state,queries,blocks,gap,'retrieval')
            previous=gap
        probe(state,torch.cat((facts,queries),1),blocks,max(dataset['gaps']),'repeat_fact_near_query')
        del state,prefix,background,queries,facts
    # Missing-label prompts contain no ground-truth token. One stream per key;
    # the identical scores are evaluated against all eight balanced labels.
    blocks=dataset['blocks']
    state=advance(tensor([b['missing_prefix'] for b in blocks]),None)
    background=tensor([b['background'] for b in blocks]);queries=tensor([b['query'] for b in blocks]);previous=0
    for gap in dataset['gaps']:
        if gap>previous:state=advance(background[:,previous:gap],state)
        probe(state,queries,blocks,gap,'missing_answer');previous=gap
    expected_rows=64*(len(dataset['gaps'])*2+1)
    count=sum(1 for _ in path.open());assert count==expected_rows
    result=dict(status='complete',arm=arm,job=os.environ['SLURM_JOB_ID'],checkpoint_step=2048,
        dataset_sha256=expected,rows=count,elapsed_seconds=time.monotonic()-started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),flags=flags,
        gpu=torch.cuda.get_device_name(),torch=torch.__version__)
    write_json(root/(arm+'-complete.json'),result)
    print('RETRIEVAL_COMPLETE '+json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--training-root',type=Path,required=True);parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--arm',choices=('block','no_memory','zero_values','virtual_disabled','null','fifo'))
    args=parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID');torch.set_num_threads(4)
    if args.prepare:prepare(args.root,args.training_root)
    else:
        assert args.arm and torch.cuda.is_available();evaluate(args.root,args.training_root,args.arm)


if __name__=='__main__':main()
