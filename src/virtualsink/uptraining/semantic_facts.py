"""Deterministic document/entity-separated semantic-fact episodes."""
import random

SYLLABLES=('Al','Be','Cor','Da','El','Fen','Gal','Har','Is','Jo','Kel','Lu','Mor','Na','Or','Pa')
RELATIONS=('employer','year','city')

def entity(i):
    return SYLLABLES[i//16]+SYLLABLES[i%16].lower()+' Voss'

def episode(split,index,paraphrase=0,swap=False):
    if split not in ('train','validation','test'):raise ValueError('bad split')
    # Person names have disjoint partitions; values share distributions across splits.
    offset={'train':0,'validation':128,'test':192}[split]
    n={'train':128,'validation':64,'test':64}[split]
    rng=random.Random(731000+index)
    ids=[offset+(2*index)%n,offset+(2*index+1)%n]
    orgs=rng.sample(('Aster','Birch','Cedar','Delta','Ember','Flint','Grove','Hazel'),2)
    cities=rng.sample(('Lydon','Merin','Norvik','Orlen','Penton','Riston','Selby','Torin'),2)
    years=rng.sample(list(range(2010,2026)),2)
    if swap:orgs.reverse();cities.reverse();years.reverse()
    people=[entity(i) for i in ids];facts=[];sentences=[];questions=[]
    for j,name in enumerate(people):
        org=orgs[j]+' Lab';city=cities[j];year=str(years[j])
        templates=(f'{name} joined {org} in {year}. {name} lives in {city}.',
                   f'In {year}, {org} hired {name}. The home city of {name} is {city}.',
                   f'{name} works for {org}; the employment began in {year}. {city} is where {name} resides.',
                   f'The employer of {name} is {org}, with a starting year of {year}. {name} is a resident of {city}.')
        sentences.append(templates[paraphrase%4])
        canonical=(f'{name} works for {org}.',f'{name} joined in {year}.',f'{name} lives in {city}.')
        facts.extend(canonical)
        q=(('Where does '+name+' work?', 'Which organization employs '+name+'?'),
           ('In which year did '+name+' join the lab?', 'When did '+name+' start working there?'),
           ('Which city does '+name+' live in?', 'What is the home city of '+name+'?'))
        for relation,answer,qq in zip(RELATIONS,(org,year,city),q):
            # Held-out question wording is never used by training.
            prompt=(('According to the record, ' if paraphrase%2 else '')+qq[0]) if split=='train' else qq[1]
            pools={'employer':[x+' Lab' for x in ('Aster','Birch','Cedar','Delta','Ember','Flint','Grove','Hazel')],
                   'year':[str(x) for x in range(2010,2026)],'city':['Lydon','Merin','Norvik','Orlen','Penton','Riston','Selby','Torin']}
            other={'employer':orgs[1-j]+' Lab','year':str(years[1-j]),'city':cities[1-j]}[relation]
            candidates=[answer,other]+rng.sample([v for v in pools[relation] if v not in (answer,other)],2)
            rng.shuffle(candidates)
            questions.append(dict(question=prompt,answer=answer,candidates=candidates,person=name,relation=relation))
    return dict(split=split,index=index,people=people,source=' '.join(sentences),facts=' '.join(facts),questions=questions)
