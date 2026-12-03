"""Factorial, paired retrieval tasks. No model outputs enter generation.

An independent unit is (split, family, background). Every factor/answer variant
of that unit must remain together in uncertainty estimates and split assignment.
This is a new synthetic suite, not an implementation of the RULER benchmark.
"""
import hashlib
import itertools
import json
import random

VERSION = 'ppr-clean-factorial-v1'
FAMILIES = ('color_bridge', 'phrase_bridge', 'code_lookup')
FACTORS = dict(distractors=(False, True), distance=(2048, 6144),
               fact_order=('value_first', 'relation_first'), query_phase=(0, 23))
VALUES = {
    'color_bridge': ('red', 'blue', 'green', 'yellow', 'black', 'white', 'orange', 'pink'),
    'phrase_bridge': ('silver oak', 'amber river', 'violet stone', 'copper meadow',
                      'ivory lantern', 'scarlet harbor', 'golden willow', 'indigo valley'),
    'code_lookup': ('north_gate', 'south_dock', 'west_tower', 'east_garden',
                    'upper_bridge', 'lower_harbor', 'outer_station', 'inner_court'),
}
NOMINAL = 8192
BLOCK = 32
PROSE = ('The maintenance archive describes roads and public buildings.\n'
         'A committee reviewed the report before the meeting.\n'
         'The library preserves the district maps for future reference.\n')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def unit_seeds(split, count):
    if split not in ('development', 'confirmation'): raise ValueError('unknown split')
    if count < 1: raise ValueError('positive background count required')
    start = 830000 if split == 'development' else 970000
    return range(start, start + count)


def records(family, entity, bridge, answer, readout='legacy'):
    if readout not in ('legacy','qa-v2'):raise ValueError('unknown readout')
    if readout=='qa-v2':
        relation,value,_=records(family,entity,bridge,answer)
        questions={
            'color_bridge':f'What is the color of {entity}?',
            'phrase_bridge':f'What access phrase is assigned to {entity}?',
            'code_lookup':f'Evaluate locations[aliases["{entity}"]]. Return the final location value.',
        }
        return relation,value,'Question: '+questions[family]+'\nAnswer:'
    if family == 'color_bridge':
        return (f'Record: {entity} uses the color of {bridge}.\n',
                f'Record: {bridge} has the color {answer}.\n',
                f'According to the records, {entity} has the color')
    if family == 'phrase_bridge':
        return (f'Record: {entity} uses the access phrase assigned to {bridge}.\n',
                f'Record: {bridge} has the access phrase {answer}.\n',
                f'According to the records, the access phrase for {entity} is')
    if family == 'code_lookup':
        return (f'aliases["{entity}"] = "{bridge}"\n',
                f'locations["{bridge}"] = "{answer}"\n',
                f'What is locations[aliases["{entity}"]]?\nAnswer:')
    raise ValueError('unknown family')


def build_unit(encode, split, family, seed, readout='legacy'):
    """Store one base array; render replaces only declared, fixed-size slots.

    Paired neutral/distractor cells share all base tokens, entities, evidence
    offsets and query tokens. Padding within overwritten slots keeps lengths
    fixed even when counterfactual answers have different tokenizations.
    """
    rng = random.Random(seed)
    entity = 'Vek' + str(seed) + 'a'
    bridge = 'Zum' + str(seed) + 'b'
    # Independent randomization, shared across every factorial cell in a unit.
    jitter = rng.choice((0, 1, 3))
    sentences=PROSE.splitlines(keepends=True)
    filler = encode(''.join(rng.choice(sentences) for _ in range(2400)))
    if len(filler) < NOMINAL + 32: raise ValueError('insufficient filler')
    pad = encode('\n')
    if len(pad) != 1: raise ValueError('one-token newline required')
    slots = []
    for block in range(10, NOMINAL // BLOCK - 10, 7):
        text = records(family, 'Other' + str(block), 'Unused' + str(block),
                       rng.choice(VALUES[family]))[1]
        tokens = encode(text)
        if len(tokens) > BLOCK: raise ValueError('distractor too long')
        slots.append(dict(start=block * BLOCK, tokens=tokens))
    example = records(family, 'ExampleA', 'ExampleB', VALUES[family][0])
    header = encode('Read the records. Return only the exact answer, then a newline.\n'
                    + example[0] + example[1] + example[2] + ' ' + VALUES[family][0] + '\n\n')
    if readout=='qa-v2':
        instructions='Read the records. Follow the reference to its final value. Answer with only that value and a newline.\n'
        if family=='code_lookup':instructions+='Evaluate the aliases lookup first, then use its result as the key in locations.\n'
        demonstrations=[]
        for number,label in enumerate((1,6)):
            a,b='Example'+str(number)+'A','Example'+str(number)+'B'
            relation,value,question=records(family,a,b,VALUES[family][label],readout)
            facts=relation+value if number==0 else value+relation
            demonstrations.append(facts+question+' '+VALUES[family][label]+'\n\n')
        header=encode(instructions+''.join(demonstrations))
    if len(header) > 9 * BLOCK: raise ValueError('header too long')
    filler[:len(header)] = header
    cells = []
    for distractors, distance, order, phase in itertools.product(*FACTORS.values()):
        low = (NOMINAL - distance) // BLOCK - jitter
        high = low + (NOMINAL // BLOCK - low) // 3
        vb, rb = (low, high) if order == 'value_first' else (high, low)
        query = encode('\n' + records(family, entity, bridge, VALUES[family][0],readout)[2])
        length = NOMINAL + phase + 1
        cells.append(dict(id=f'd{int(distractors)}-s{distance}-o{order}-q{phase}',
            distractors=distractors, distance=distance, fact_order=order,
            query_phase=phase, length=length, query_start=length-len(query),
            query_tokens=query, value_block=vb, relation_block=rb))
    # Two labels per unit, balanced by seed; NOT two independent observations.
    labels = [seed % 8, (seed + 4) % 8]
    return dict(id=f'{split}-{family}-{seed}', split=split, family=family,readout=readout,
                background_seed=seed, entity=entity, bridge=bridge, base=filler[:NOMINAL+32],
                pad_id=pad[0], distractor_slots=slots, cells=cells, labels=labels,
                answer_texts=list(VALUES[family]),
                answer_tokens=[encode(' ' + x) + pad for x in VALUES[family]])


def materialize(unit, cell, label, encode, *, near=False):
    if not 0 <= label < 8: raise ValueError('invalid answer')
    ids = unit['base'][:cell['length']].copy()
    protected = {cell['value_block'], cell['relation_block']}
    changed_slots = []
    for slot in unit['distractor_slots']:
        if slot['start'] // BLOCK in protected: continue
        if cell['distractors']:
            ids[slot['start']:slot['start']+BLOCK] = slot['tokens'] + [unit['pad_id']]*(BLOCK-len(slot['tokens']))
        changed_slots.append([slot['start'], slot['start']+BLOCK])
    relation, value, _ = records(unit['family'], unit['entity'], unit['bridge'], unit['answer_texts'][label],unit.get('readout','legacy'))
    evidence = []
    for kind, block, text in [('relation', cell['relation_block'], relation), ('value', cell['value_block'], value)]:
        tokens = encode(text)
        if len(tokens) > BLOCK-1: raise ValueError('evidence does not fit tile')
        start = block*BLOCK+1
        ids[block*BLOCK:(block+1)*BLOCK] = [unit['pad_id']]+tokens+[unit['pad_id']]*(BLOCK-1-len(tokens))
        evidence.append(dict(kind=kind, block=block, start=start, end=start+len(tokens)))
    ids[cell['query_start']:] = cell['query_tokens']
    if near:
        tokens = encode(relation+value)
        end = cell['query_start']; start=end-len(tokens)
        if len(tokens)+len(cell['query_tokens']) > 128: raise ValueError('near facts exceed window')
        ids[start:end] = tokens
    if len(ids) != cell['length'] or (len(ids)-1)%BLOCK != cell['query_phase']:
        raise ValueError('length/phase changed')
    if max(e['end'] for e in evidence) >= cell['query_start']-128: raise ValueError('facts not remote')
    return dict(input_ids=ids, evidence=evidence, distractor_slots=changed_slots,
                query_start=cell['query_start'], answer_tokens=unit['answer_tokens'][label],
                answer_text=unit['answer_texts'][label])


def build_dataset(encode, split='development', backgrounds_per_family=4, *, readout='legacy', seed_start=None):
    # Entities/seeds across families are distinct independent units only if the
    # base realization differs; family-specific seed offsets ensure that here.
    if split=='confirmation' and seed_start is not None:raise ValueError('confirmation seed rule is fixed')
    seeds=unit_seeds(split,backgrounds_per_family) if seed_start is None else range(seed_start,seed_start+backgrounds_per_family)
    units=[build_unit(encode, split, family, seed+10000*i,readout) for i,family in enumerate(FAMILIES)
           for seed in seeds]
    data=dict(format=VERSION, split=split, factors=FACTORS, families=FAMILIES, units=units,
              independent_backgrounds=len(units), examples=sum(len(u['cells'])*len(u['labels']) for u in units))
    validate(data, encode)
    return data


def validate(data, encode):
    ids=set()
    for unit in data['units']:
        if unit['id'] in ids: raise ValueError('duplicate unit')
        ids.add(unit['id'])
        if len(unit['cells']) != 16: raise ValueError('factorial incomplete')
        cells={c['id']:c for c in unit['cells']}
        if len(cells)!=16: raise ValueError('duplicate cell')
        for cell in unit['cells']:
            rendered=materialize(unit,cell,unit['labels'][0],encode)
            if cell['distractors']: continue
            mate=cells[cell['id'].replace('d0-', 'd1-',1)]
            other=materialize(unit,mate,unit['labels'][0],encode)
            if rendered['evidence']!=other['evidence'] or cell['query_tokens']!=mate['query_tokens']:
                raise ValueError('pair confounded')
            allowed={i for a,b in rendered['distractor_slots'] for i in range(a,b)}
            actual={i for i,(a,b) in enumerate(zip(rendered['input_ids'],other['input_ids'])) if a!=b}
            if not actual or not actual<=allowed: raise ValueError('unpaired context difference')
            alternate=materialize(unit,cell,unit['labels'][1],encode)
            value=next(e for e in rendered['evidence'] if e['kind']=='value')['block']
            delta={i for i,(a,b) in enumerate(zip(rendered['input_ids'],alternate['input_ids'])) if a!=b}
            if not delta or any(i//BLOCK!=value for i in delta): raise ValueError('answer leakage')
