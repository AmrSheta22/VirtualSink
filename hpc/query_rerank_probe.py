"""Fresh, frozen backgrounds for candidate-discovery versus rereading diagnostics."""
import random
from weak_diffusion_probe import COLORS,materialize,content_hash


def build_probe(encode,backgrounds=None):
    choices=[encode(' '+c) for c in COLORS];unknown=encode(' unknown')
    if any(len(x)!=1 for x in choices+[unknown]):raise ValueError('single-token colors required')
    backgrounds=backgrounds or [
        (607,617,'The town council reviewed the station roof. Workers counted the tools and checked the timber.\n'),
        (809,829,'The museum catalog describes pottery and furniture. Staff recorded the delivery dates and shelf numbers.\n'),
        (1009,419,'The garden committee discussed paths and drainage. A report listed repairs to the fence and gate.\n'),
        (1201,953,'The harbor office checked warehouses and shipping records. Inspectors measured the doors and windows.\n')]
    groups=[];distances=[96,160,232,320]
    for seed,key,prose in backgrounds:
        header=encode('Read the records and complete the final sentence with one color.\n'
          'Record: Item 101 has the color red.\nAccording to the record, item 101 has the color red.\n'
          'Record: Item 102 has the color blue.\nAccording to the record, item 102 has the color blue.\n\n')
        prefix=encode(f'\nRecord: Item {key} has the color');suffix=encode('.\n')
        query=encode(f'\nAccording to the record, item {key} has the color')
        for distance in distances:
            offset=random.Random(seed+distance).randrange(100)
            ids=encode(prose*200)[offset:offset+512];ids[:len(header)]=header
            query_start=512-len(query);ids[query_start:]=query
            label=511-distance;start=label-len(prefix);fact=prefix+[unknown[0]]+suffix
            near_start=query_start-len(fact)
            assert start>len(header) and start+len(fact)<near_start and 511-near_start-len(prefix)<124
            ids[start:start+len(fact)]=fact
            groups.append(dict(id=f'background{seed}-d{distance}',seed=seed,distance=distance,
                template=ids,label_position=label,query_start=query_start,near_start=near_start,
                fact=fact,label_offset=len(prefix),fact_start=start,fact_end=start+len(fact)))
    probe=dict(format='query-rerank-counterfactual-v1',length=512,candidates=[x[0] for x in choices],
        colors=COLORS,unknown_id=unknown[0],groups=groups,distances=distances)
    validate_probe(probe);return probe


def validate_probe(probe):
    assert len(probe['groups'])==16 and len(set(probe['candidates']))==8
    for g in probe['groups']:
        rows=[materialize(probe,g,i) for i in range(8)]
        assert all(len(r)==512 for r in rows)
        assert 511-g['label_position']==g['distance']
        assert g['fact_start']+g['label_offset']==g['label_position']
        for row in rows[1:]:assert [i for i,(a,b) in enumerate(zip(rows[0],row)) if a!=b]==[g['label_position']]
        assert all(materialize(probe,g,i,'missing')==materialize(probe,g,0,'missing') for i in range(8))
    return True
