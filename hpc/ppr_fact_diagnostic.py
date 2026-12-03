"""Paired fact-coverage measurements and budget-preserving oracle route swaps.

Coverage describes direct access by the final query block, not attention mass
or proven information flow. Layers are zero based; one group has two slots.
"""
import hashlib
import json
import math
from pathlib import Path
import statistics

BASES=('semantic','ppr_dyadic_k8')
ARMS=('baseline','relation_all','value_all','both_early','both_middle','both_late','both_all')


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def targets(arm,layer,layers=24):
    if arm not in ARMS:raise ValueError('unknown intervention')
    if layers%3 or not 0<=layer<layers:raise ValueError('layer partition')
    if arm=='baseline':return ()
    if arm=='relation_all':return ('relation',)
    if arm=='value_all':return ('value',)
    third=layers//3
    active=(arm=='both_all' or arm=='both_early' and layer<third
            or arm=='both_middle' and third<=layer<2*third
            or arm=='both_late' and layer>=2*third)
    return ('relation','value') if active else ()


def swapped_selection(selected,required,row,gap,budget=2):
    """Force requested blocks, retain other baseline slots in order, then fill.

    Only locations enter this function. No truth/candidate tokens are supplied.
    """
    if len(set(required))!=len(required) or len(required)>budget:
        raise ValueError('invalid forced block count')
    if any(j<0 or j>=row-gap for j in required):raise ValueError('nonremote forced block')
    chosen=list(required)
    for j in [*selected,*range(row-gap-1,-1,-1)]:
        if len(chosen)==budget:break
        if j>=0 and j not in chosen:
            if j>=row-gap:raise ValueError('nonremote baseline block')
            chosen.append(j)
    return chosen+[-1]*(budget-len(chosen))


def coverage(record,evidence):
    blocks={s['kind']:s['block'] for s in evidence}
    if set(blocks)!={'relation','value'}:raise ValueError('two distinct fact roles required')
    groups=[set(j for j in row if j>=0) for row in record['selected_by_kv_group']]
    if not groups:raise ValueError('missing KV groups')
    by_group=[dict(relation=blocks['relation'] in g,value=blocks['value'] in g,
                   both=set(blocks.values())<=g) for g in groups]
    union=set().union(*groups)
    return dict(groups=by_group,relation_fraction=statistics.mean(g['relation'] for g in by_group),
        value_fraction=statistics.mean(g['value'] for g in by_group),
        both_fraction=statistics.mean(g['both'] for g in by_group),
        union_both=set(blocks.values())<=union)


def summarize_trace(row,group):
    layers=[coverage(r,group['evidence']) for r in row['routes']]
    relation=[i for i,r in enumerate(layers) if r['relation_fraction']>0]
    value=[i for i,r in enumerate(layers) if r['value_fraction']>0]
    return dict(group=row['group'],truth=row['truth'],choice_correct=row['choice_correct'],
        layers=layers,any_same_group_both=any(x['both_fraction']>0 for x in layers),
        any_layer_union_both=any(x['union_both'] for x in layers),
        anywhere_both=bool(relation and value),
        relation_then_value=any(a<b for a in relation for b in value),
        first_relation_layer=min(relation,default=None),first_value_layer=min(value,default=None))


def hardest_groups(dataset):
    groups=[g for g in dataset['groups'] if g['primary'] and g['hops']==2
            and g['nominal_context']==8192 and g['requested_distance']==6144]
    if len(groups)!=3 or {g['data_seed'] for g in groups}!={1729,2718,3141}:
        raise ValueError('hardest condition coverage')
    return groups


def load_parent(root):
    """Verify original, completed experiment evidence without importing a model."""
    root=Path(root);identity=json.loads((root/'dataset-identity.json').read_text())
    if digest(root/'dataset.json')!=identity['file_sha256']:raise ValueError('dataset changed')
    gate=json.loads((root/'gate.json').read_text())
    if not gate['passed'] or gate['max_hidden_error']!=0:raise ValueError('original interception gate')
    report=json.loads((root/'REPORT.json').read_text())
    if not report['complete'] or not report['qualification']['2']['qualified_for_answer_comparison']:
        raise ValueError('original study incomplete or two-fact task unqualified')
    dataset=json.loads((root/'dataset.json').read_text());groups=hardest_groups(dataset)
    wanted={g['id'] for g in groups};rows={}
    for base in (*BASES,'oracle'):
        folder=root/'results'/base;done=json.loads((folder/'complete.json').read_text())
        if done['scores_sha256']!=digest(folder/'scores.jsonl'):raise ValueError('parent scores changed')
        if done['parameter_sha256']!=gate['parameter_sha256'] or done['prefix_sha256']!=gate['prefix_sha256']:
            raise ValueError('parent model identity mismatch')
        scored=[json.loads(s) for s in (folder/'scores.jsonl').read_text().splitlines()]
        scored=[r for r in scored if r['group'] in wanted]
        if {(r['group'],r['truth']) for r in scored}!={(g,i) for g in wanted for i in range(8)} or len(scored)!=24:
            raise ValueError('parent score coverage')
        if any(len(r['routes'])!=24 for r in scored):raise ValueError('parent layer coverage')
        rows[base]=scored
    return dataset,groups,rows


def analyze_parent(parent,output):
    _,groups,rows=load_parent(parent);lookup={g['id']:g for g in groups};summary={}
    for base,scored in rows.items():
        traces=[summarize_trace(r,lookup[r['group']]) for r in scored]
        summary[base]=dict(examples=len(scored),backgrounds=3,
            choice_accuracy=statistics.mean(r['choice_correct'] for r in scored),
            any_same_group_both_fraction=statistics.mean(t['any_same_group_both'] for t in traces),
            anywhere_both_fraction=statistics.mean(t['anywhere_both'] for t in traces),
            by_layer=[dict(layer=l,relation_fraction=statistics.mean(t['layers'][l]['relation_fraction'] for t in traces),
                value_fraction=statistics.mean(t['layers'][l]['value_fraction'] for t in traces),
                both_fraction=statistics.mean(t['layers'][l]['both_fraction'] for t in traces),
                union_both_fraction=statistics.mean(t['layers'][l]['union_both'] for t in traces)) for l in range(24)],
            traces=traces)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    (output/'coverage.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# Two-fact routing diagnostic','',
        'Hardest aligned 8K/6K condition; three backgrounds, eight counterfactual labels each. '
        'Direct selected-block coverage does not prove attention use or information flow.','',
        '| Router | Answer accuracy | Any same-group both-fact access | Both facts accessed anywhere across layers/groups |',
        '|---|---:|---:|---:|']
    for base,x in summary.items():
        lines.append(f"| {base} | {x['choice_accuracy']:.1%} | {x['any_same_group_both_fraction']:.1%} | {x['anywhere_both_fraction']:.1%} |")
    lines+=['','The eight labels share a background; they are paired counterfactuals, not eight independent contexts.',
            'Oracle swaps follow in a separately frozen GPU experiment. No answer-accuracy inference uses the unqualified single-fact task.']
    (output/'coverage.md').write_text('\n'.join(lines)+'\n')
    return summary


def make_hook(base,arm,graph,layers=24):
    """Wrap the original route controller; preserve non-query rows exactly."""
    import torch
    from ppr_distance_router import RouteIntervention
    class FactHook(RouteIntervention):
        def __init__(self):super().__init__(base,graph)
        def __call__(self,q,k,cfg):
            layer=len(self.records);out=super().__call__(q,k,cfg)
            roles=targets(arm,layer,layers)
            self.records[-1]['forced_roles']=list(roles)
            if not roles:return out
            blocks={s['kind']:s['block'] for s in self.group['evidence']}
            required=[blocks[r] for r in roles]
            chosen,bias,stats=out;row=self.group['query_block']
            if chosen.shape[0]!=1 or chosen.shape[-1]!=2:raise ValueError('unexpected route budget')
            selected=chosen[0,:,row,:].detach().cpu().tolist()
            forced=[swapped_selection(z,required,row,math.ceil((cfg.window-1)/cfg.block_size)) for z in selected]
            changed=chosen.clone();changed[0,:,row,:]=torch.tensor(forced,device=q.device)
            # All policies in this experiment are ungated, including the slots swapped here.
            if torch.count_nonzero(bias).item()!=0:raise ValueError('unexpected gate bias')
            if not torch.equal(chosen[:,:,:row],changed[:,:,:row]) or not torch.equal(chosen[:,:,row+1:],changed[:,:,row+1:]):
                raise ValueError('non-query routes changed')
            wanted=set(blocks.values());hits=set(j for z in forced for j in z)&wanted
            self.records[-1].update(selected_by_kv_group=forced,union_hits=sorted(hits),
                mean_group_recall=statistics.mean(len(set(z)&wanted)/len(wanted) for z in forced))
            return changed,bias,stats
    return FactHook()
