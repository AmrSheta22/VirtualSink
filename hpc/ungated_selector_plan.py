"""Pure construction of the missing ungated semantic-selector comparison."""
import copy
import random


def build_plan(original, split_lengths):
    plan=copy.deepcopy(original)
    by_method_seed={(c['method'],c['seed']):c for c in original['cases']}
    cases=[]
    for seed in original['seeds']:
        ppr=copy.deepcopy(by_method_seed['ppr_semantic_k8_ungated',seed])
        semantic=copy.deepcopy(by_method_seed['semantic_topk',seed])
        if ppr['router']['gate']!='none': raise ValueError('PPR control must already be ungated')
        semantic.update(id=f'semantic_topk_ungated-seed{seed}',method='semantic_topk_ungated')
        semantic['router']['gate']='none'
        cases.extend([ppr,semantic])
    plan['cases']=cases
    plan['methods']=['ppr_semantic_k8_ungated','semantic_topk_ungated']
    plan['concurrency']=1
    plan['scope']='Missing ungated semantic top-k training control; same three data orders, original initialization, frozen KV and 24-update budget. PPR controls rerun from scratch. Additional same-corpus held-out blocks fixed before training; no long-context or cross-corpus generalization claim.'
    extra={}
    for offset,(split,count,old_count) in enumerate([
            ('validation',16,original['validation_blocks']),('test',32,original['test_blocks'])]):
        if split_lengths[split]-old_count<count: raise ValueError('not enough disjoint blocks')
        extra[split]=sorted(random.Random(20261105+offset).sample(range(old_count,split_lengths[split]),count))
    return plan,extra


def validate_matched_plan(plan, original, extra):
    if len(plan['cases'])!=6 or len({c['id'] for c in plan['cases']})!=6:
        raise ValueError('six unique training cases required')
    for key in ['seeds','training_order','seq_len','steps','accumulation','lr','chunk_size',
                'validation_blocks','test_blocks','model','model_revision']:
        if plan[key]!=original[key]: raise ValueError('training budget/order/initialization changed: '+key)
    previous={(c['method'],c['seed']):c for c in original['cases']}
    for c in plan['cases']:
        if c['router']['gate']!='none': raise ValueError('every training arm must be ungated')
        if c['method']=='ppr_semantic_k8_ungated':
            if c!=previous[c['method'],c['seed']]: raise ValueError('PPR control changed')
        elif c['method']=='semantic_topk_ungated':
            expected=copy.deepcopy(previous['semantic_topk',c['seed']])
            expected.update(id=c['id'],method=c['method']);expected['router']['gate']='none'
            if c!=expected: raise ValueError('semantic control changes more than the gate policy')
        else: raise ValueError('unexpected method')
    for split,n,old in [('validation',16,original['validation_blocks']),('test',32,original['test_blocks'])]:
        if len(extra[split])!=n or len(set(extra[split]))!=n or min(extra[split])<old:
            raise ValueError('additional held-out blocks overlap or repeat')
