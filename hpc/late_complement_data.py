"""Fresh, outcome-independent instances from the pinned parent task generator."""
import hashlib
import json

SEED_TRIPLES=((4101,4102,4103),(5201,5202,5203),(6301,6302,6303),(7401,7402,7403))


def template_hash(group):
    return hashlib.sha256(json.dumps(group['template'],separators=(',',':')).encode()).hexdigest()


def build_fresh(encode,benchmark,parent):
    groups=[];previous=benchmark.SEEDS
    try:
        for seeds in SEED_TRIPLES:
            benchmark.SEEDS=seeds
            generated=benchmark.build_dataset(encode)
            groups.extend(g for g in generated['groups'] if g['primary'] and g['hops']==2
                and g['nominal_context']==8192 and g['requested_distance']==6144)
    finally:benchmark.SEEDS=previous
    old={template_hash(g) for g in parent['groups']}
    if len(groups)!=12 or len({g['id'] for g in groups})!=12:raise ValueError('fresh context coverage')
    if any(template_hash(g) in old for g in groups) or len({template_hash(g) for g in groups})!=12:
        raise ValueError('reused or duplicated context')
    if set(g['data_seed'] for g in groups)&set(g['data_seed'] for g in parent['groups']):
        raise ValueError('data seed reused')
    if any(g['length']!=8193 or g['alignment']!=0 for g in groups):raise ValueError('unaligned condition')
    return dict(format='late-complement-fresh-v1',groups=groups,backgrounds=12,examples=96,
        colors=generated['colors'],candidates=generated['candidates'],
        generation_seeds=[s for triple in SEED_TRIPLES for s in triple],
        neutral_backgrounds=sum(not g['interference'] for g in groups),
        interfering_backgrounds=sum(g['interference'] for g in groups),
        notes='Fresh generated backgrounds using the same task template; not new trained-model seeds. Eight labels share each background. No outcome selection.')
