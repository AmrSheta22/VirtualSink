"""Short, paired counterfactual color retrieval; one-token source interventions."""
import hashlib
import json
import random

COLORS=('red','blue','green','yellow','black','white','orange','pink')
DISTANCES=(64,120,160,240,320)
PROSE=('The archive contains notes about roads and buildings.\n'
       'Workers inspected the bridge during the morning.\n'
       'The library keeps records of meetings and repairs.\n')


def build_probe(encode):
    choices=[encode(' '+c) for c in COLORS];unknown=encode(' unknown')
    if any(len(c)!=1 for c in choices) or len(unknown)!=1:raise ValueError('single-token answer candidates required')
    candidates=[c[0] for c in choices]
    if len(set(candidates))!=8 or unknown[0] in candidates:raise ValueError('distinct candidates required')
    groups=[]
    for seed,key in [(191,731),(383,483)]:
        header=encode('Read the records and complete the final sentence with one color.\n'
          'Record: Item 101 has the color red.\nAccording to the record, item 101 has the color red.\n'
          'Record: Item 102 has the color blue.\nAccording to the record, item 102 has the color blue.\n\n')
        query=encode(f'\nAccording to the record, item {key} has the color')
        prefix=encode(f'\nRecord: Item {key} has the color');suffix=encode('.\n')
        filler=encode(PROSE*200)
        for distance in DISTANCES:
            rng=random.Random(seed+distance);offset=rng.randrange(0,100)
            ids=filler[offset:offset+512].copy();ids[:len(header)]=header
            query_start=512-len(query);ids[query_start:]=query
            label=511-distance;start=label-len(prefix);fact=prefix+[unknown[0]]+suffix
            if start<=len(header) or start+len(fact)>=query_start:raise ValueError('fact overlaps header/query')
            ids[start:start+len(fact)]=fact
            near_start=query_start-len(fact)
            if near_start<=start+len(fact) or 511-(near_start+len(prefix))>=124:raise ValueError('invalid near control')
            groups.append(dict(id=f'background{seed}-d{distance}',seed=seed,distance=distance,
                template=ids,label_position=label,query_start=query_start,near_start=near_start,
                fact=fact,label_offset=len(prefix)))
    data=dict(format='weak-diffusion-color-probe-v1',length=512,candidates=candidates,colors=COLORS,
        unknown_id=unknown[0],groups=groups,distances=DISTANCES,
        scope='Eight-way next-token choice, paired counterfactual sources, whole-model512-token contexts. Distance beyond one layer W is not outside the full stacked model receptive field.',
        qualification='Near-copy accuracy must be >=0.75 for retrieval accuracy to support a capability claim; otherwise report descriptive/unqualified. No benchmark-specific training.')
    validate_probe(data)
    return data


def materialize(data,group,truth,control='retrieval'):
    if control not in ('retrieval','missing','near'):raise ValueError('invalid input control')
    ids=group['template'].copy()
    if control!='missing':ids[group['label_position']]=data['candidates'][truth]
    if control=='near':
        fact=group['fact'].copy();fact[group['label_offset']]=data['candidates'][truth]
        left=group['near_start'];ids[left:left+len(fact)]=fact
    return ids


def validate_probe(data):
    assert len(data['groups'])==10 and len(data['candidates'])==8
    for g in data['groups']:
        rows=[materialize(data,g,i) for i in range(8)]
        assert all(len(r)==512 for r in rows)
        for row in rows[1:]:assert [i for i,(a,b) in enumerate(zip(rows[0],row)) if a!=b]==[g['label_position']]
        assert 511-g['label_position']==g['distance']
        assert all(materialize(data,g,i,'missing')==materialize(data,g,0,'missing') for i in range(8))
    return True


def content_hash(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()
