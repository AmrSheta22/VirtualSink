"""Frozen counterfactual long-distance color retrieval and router metadata.

Eight answer variants share one tokenized template and differ at exactly one
far source token. Ground-truth answer tokens are never appended to the query.
"""
import hashlib
import json
import random

COLORS=('red','blue','green','yellow','black','white','orange','pink')
CONDITIONS=((4096,256),(4096,2048),(8192,2048),(8192,6144))
SEEDS=(1729,2718,3141)
PROSE=(
    'The archive contains notes about local roads and public buildings.',
    'Workers repaired the bridge after inspecting its supporting structure.',
    'A committee reviewed the maintenance schedule during the meeting.',
    'The library keeps several reports about the history of the district.',
    'A visitor followed the path from the station to the museum.',
    'The engineer explained how the equipment should be checked each month.',
)


def payload_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def build_dataset(encode):
    candidates=[encode(' '+word) for word in COLORS]
    if any(len(x)!=1 for x in candidates) or len({x[0] for x in candidates})!=8:
        raise ValueError('eight distinct single-token answers required')
    candidates=[x[0] for x in candidates]
    missing=encode(' unknown')
    if len(missing)!=1 or missing[0] in candidates:raise ValueError('single-token missing marker required')
    groups=[]
    for seed_index,seed in enumerate(SEEDS):
        for condition,(nominal,distance) in enumerate(CONDITIONS):
            for hops in (1,2):
                base_id=f'data{seed}-n{nominal}-d{distance}-hop{hops}'
                rng=random.Random(seed+20261105+condition*37+hops*100)
                key=rng.randrange(300,700);bridge=rng.randrange(750,900)
                interference=(seed_index+condition+hops)%2==0
                header=('Read the records and complete the last sentence with one color.\n'
                    'Record: Item 101 has the color red.\n'
                    'According to the record, item 101 has the color red.\n'
                    'Record: Item 102 has the color blue.\n'
                    'According to the record, item 102 has the color blue.\n\n')
                if hops==2:
                    header+=('Record: Item 103 uses the color of item 104.\n'
                             'Record: Item 104 has the color green.\n'
                             'According to the records, item 103 has the color green.\n\n')
                header_ids=encode(header)
                query=encode(f'\nAccording to the {"record" if hops==1 else "records"}, item {key} has the color')
                value_prefix=encode(f'Record: Item {key if hops==1 else bridge} has the color')
                value_fact=value_prefix+[missing[0]]+encode('.\n')
                relation=encode(f'Record: Item {key} uses the color of item {bridge}.\n') if hops==2 else None
                if len(value_fact)>30 or relation is not None and len(relation)>30:
                    raise ValueError('every evidence fact must fit within one 32-token block')
                # Filler never uses either target key. Its colors, when present,
                # are sampled independently of all eight counterfactual labels.
                sentences=[]
                for _ in range(2200):
                    sentences.append(rng.choice(PROSE))
                    if interference:
                        sentences.append(f'Record: Item {rng.randrange(9000,10000)} has the color {rng.choice(COLORS)}.')
                background=encode('\n'.join(sentences)+'\n')
                if len(background)<nominal+32:raise ValueError('insufficient background')
                query_block=nominal//32
                jitter=(seed_index+condition+hops)%3  # includes direct shortcuts and non-shortcut ages
                if jitter==2:jitter=3
                value_block=(nominal-distance)//32-jitter
                value_start=value_block*32+rng.randrange(1,33-len(value_fact))
                spans=[dict(kind='value',block=value_block,start=value_start,end=value_start+len(value_fact))]
                relation_start=None
                if hops==2:
                    relation_block=value_block+(query_block-value_block)//3
                    relation_start=relation_block*32+rng.randrange(1,33-len(relation))
                    spans.append(dict(kind='relation',block=relation_block,start=relation_start,end=relation_start+len(relation)))
                offsets=[0,16] if nominal==8192 and distance==6144 else [0]
                for alignment in offsets:
                    length=nominal+alignment+1;ids=background[:length].copy()
                    ids[:len(header_ids)]=header_ids
                    ids[value_start:value_start+len(value_fact)]=value_fact
                    if relation is not None:ids[relation_start:relation_start+len(relation)]=relation
                    query_start=length-len(query);ids[query_start:]=query
                    if len(ids)!=length or min(x['start'] for x in spans)<=len(header_ids):
                        raise ValueError('evidence overlaps header or changes total length')
                    if max(x['end'] for x in spans)>=query_start:raise ValueError('evidence overlaps question')
                    if any(x['block']>=query_block-4 for x in spans):raise ValueError('evidence must be wholly remote')
                    label_position=value_start+len(value_prefix)
                    groups.append(dict(id=base_id+f'-align{alignment}',base_group=base_id,data_seed=seed,
                        nominal_context=nominal,length=length,requested_distance=distance,hops=hops,
                        interference=interference,alignment=alignment,primary=alignment==0,
                        template=ids,candidates=candidates,missing_id=missing[0],label_position=label_position,
                        prediction_position=length-1,query_start=query_start,query_length=len(query),
                        query_block=query_block,evidence=spans,
                        actual_label_distance=length-1-label_position,
                        repeat_value_fact=value_fact,repeat_label_offset=len(value_prefix),repeat_relation=relation))
    dataset=dict(format='ppr-distance-counterfactual-v1',colors=list(COLORS),candidates=candidates,
                 seeds=list(SEEDS),groups=groups,primary_groups=24,alignment_stress_groups=6,
                 primary_examples=192,alignment_stress_examples=48,chance_accuracy=.125,
                 notes='Three data-generation seeds, one common fixed trained checkpoint. Eight labels per background are paired counterfactuals, not independent examples.')
    validate_dataset(dataset)
    return dataset


def materialize(group,truth,control='retrieval'):
    if control not in ('retrieval','missing','repeat_near'):raise ValueError('unknown input control')
    ids=group['template'].copy()
    if control!='missing':ids[group['label_position']]=group['candidates'][truth]
    if control=='repeat_near':
        value=group['repeat_value_fact'].copy();value[group['repeat_label_offset']]=group['candidates'][truth]
        repeat=(group['repeat_relation'] or [])+value
        end=group['query_start'];start=end-len(repeat)
        if start<=group['prediction_position']-128:raise ValueError('repeated evidence must fit local window')
        ids[start:end]=repeat
    if len(ids)!=group['length']:raise ValueError('materialization changed sequence length')
    return ids


def validate_dataset(dataset):
    if len(dataset['groups'])!=30 or len({g['id'] for g in dataset['groups']})!=30:
        raise ValueError('expected 30 unique groups')
    if sum(g['primary'] for g in dataset['groups'])!=24:raise ValueError('primary group coverage')
    for group in dataset['groups']:
        rows=[materialize(group,i) for i in range(8)]
        for row in rows[1:]:
            changed=[i for i,(a,b) in enumerate(zip(rows[0],row)) if a!=b]
            if changed!=[group['label_position']]:raise ValueError('counterfactual changes more than source label')
        if any(materialize(group,i,'missing')!=materialize(group,0,'missing') for i in range(1,8)):
            raise ValueError('missing-answer control leaks a label')
        if group['prediction_position']-group['label_position']!=group['actual_label_distance']:
            raise ValueError('distance arithmetic')
        if group['actual_label_distance']>1024 and group['requested_distance']<2048:
            raise ValueError('unexpected distance stratum')
        for span in group['evidence']:
            if span['start']//32!=span['block'] or (span['end']-1)//32!=span['block']:
                raise ValueError('evidence crosses block boundaries')
            if span['end']>group['query_block']*32-128:raise ValueError('evidence overlaps routing window')


def local_horizon_blocks(steps=8,window=128,block_size=32):return steps*((window+block_size-1)//block_size)
