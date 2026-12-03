"""Position-preserving development interventions; no reader or sink changes."""
import hashlib
import json

from ppr_clean_benchmark import materialize, records

CONDITIONS=('A','B','C','D')
INSTRUCTIONS='Read the records. Follow the reference to its final value. Answer with only that value and a newline.\n'
CODE_INSTRUCTIONS='Evaluate the aliases lookup first, then use its result as the key in locations.\n'


def digest(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()


def render(unit,cell,label,encode,condition):
    if condition not in CONDITIONS:raise ValueError('unknown condition')
    original=materialize(unit,cell,label,encode,near=False)
    result=dict(original,input_ids=original['input_ids'].copy())
    instruction=encode(INSTRUCTIONS+(CODE_INSTRUCTIONS if unit['family']=='code_lookup' else ''))
    # This is a verbatim repeat of the original instruction prefix, not new demos.
    if unit['base'][:len(instruction)]!=instruction:raise ValueError('instructions not verbatim original prefix')
    variants=[records(unit['family'],unit['entity'],unit['bridge'],v,unit['readout']) for v in unit['answer_texts']]
    widths={kind:max(len(encode(v[j])) for v in variants) for j,kind in enumerate(('relation','value'))}
    order=('value','relation') if cell['fact_order']=='value_first' else ('relation','value')
    cursor=cell['query_start']-len(instruction)-sum(widths.values())
    slots=[]
    for kind,width in [('instructions',len(instruction))]+[(k,widths[k]) for k in order]:
        slots.append(dict(kind=kind,start=cursor,end=cursor+width));cursor+=width
    if cursor!=cell['query_start']:raise ValueError('slot layout')
    spans=[]
    for slot in slots:
        start,end=slot['start'],slot['end'];kind=slot['kind']
        if original['input_ids'][start:end]!=unit['base'][start:end]:raise ValueError('slot not neutral filler')
        enabled=condition in ('B','D') if kind=='instructions' else condition in ('C','D')
        if enabled:
            tokens=instruction if kind=='instructions' else encode(variants[label][0 if kind=='relation' else 1])
            result['input_ids'][start:end]=tokens+[unit['pad_id']]*(end-start-len(tokens))
            spans.append(dict(kind=kind,start=start,end=start+len(tokens),token_ids=tokens))
    reserved={p for s in slots for p in range(s['start'],s['end'])}
    if any(a!=b and i not in reserved for i,(a,b) in enumerate(zip(original['input_ids'],result['input_ids']))):
        raise ValueError('non-slot mutation')
    if len(result['input_ids'])!=cell['length'] or result['input_ids'][cell['query_start']:]!=cell['query_tokens']:
        raise ValueError('query length/alignment changed')
    if condition=='A' and result['input_ids']!=original['input_ids']:raise ValueError('A changed')
    for e in original['evidence']:
        if result['input_ids'][e['start']:e['end']]!=original['input_ids'][e['start']:e['end']]:
            raise ValueError('remote evidence changed')
    tokens=[dict(kind=s['kind'],position=p,token_id=t) for s in spans for p,t in zip(range(s['start'],s['end']),s['token_ids'])]
    visibility=[]
    # Sixteen predictions: the first uses the final question position. Later
    # predictions consume up to fifteen generated tokens at original positions.
    for step in range(16):
        q=cell['length']-1+step;lo=q-127
        visible=[lo<=t['position']<=q and result['input_ids'][t['position']]==t['token_id'] for t in tokens]
        if not all(visible):raise ValueError('local payload expires during generation')
        visibility.append(dict(step=step,query_position=q,local_start=lo,token_visible=visible))
    result['intervention']=dict(condition=condition,reserved_slots=slots,local_spans=spans,
        local_tokens=tokens,static_generation_visibility=visibility,
        original_input_sha256=digest(original['input_ids']),input_sha256=digest(result['input_ids']),
        copied_facts_are_capability_control=condition in ('C','D'))
    return result


class VisibilityGuard:
    """Observe actual gathered LOCAL indices, without changing attention math."""
    def __init__(self,model,state):
        import ppr_sparse_reader as reader
        self.state=state;self.layer=None;self.payload=None;self.checked={};self.enabled=False
        self.hooks=[layer.self_attn.register_forward_pre_hook(self.set_layer) for layer in model.model.layers]
        self.original=reader.gathered_attention
        def wrapped(*args,**kwargs):
            previous=kwargs.get('observe')
            if self.enabled and self.state.phase!='context':
                def observe(p,ids,valid,*rest):
                    self.observe(p,ids,valid)
                    if previous is not None:previous(p,ids,valid,*rest)
                kwargs['observe']=observe
            return self.original(*args,**kwargs)
        self.wrapped=wrapped;reader.gathered_attention=wrapped

    def set_layer(self,module,args):self.layer=module.layer_idx

    def reset(self,rendered,device):
        import torch
        self.payload=rendered['intervention'];self.checked={};self.enabled=True
        self.positions=torch.tensor([t['position'] for t in self.payload['local_tokens']],device=device,dtype=torch.long)

    def observe(self,p,ids,valid):
        import torch
        if self.layer is None:raise ValueError('missing layer identity')
        if ids.shape[-1] not in (128,192):raise ValueError('unexpected read budget')
        local=ids[...,:128];mask=valid[...,:128]
        expected=p[:,None]-torch.arange(127,-1,-1,device=p.device)
        if not bool((local==expected).all()):raise ValueError('local gather differs from fixed SWA')
        if len(self.positions):
            present=((local[...,None]==self.positions)&mask[...,None]).any(-2)
            if not bool(present.all()):raise ValueError('payload token missing from an actual local attention row')
        for pos in p.tolist():self.checked.setdefault((self.state.phase,pos),set()).add(self.layer)

    def finish(self,length,generated_ids,layers=24):
        result=[]
        for step in range(len(generated_ids)):
            pos=length-1+step;phase='question' if step==0 else 'generation'
            seen=self.checked.get((phase,pos),set())
            if seen!=set(range(layers)):raise ValueError('missing per-layer generation visibility proof')
            result.append(dict(step=step,query_position=pos,checked_layers=sorted(seen),
                               token_visible=[True]*len(self.payload['local_tokens'])))
        return dict(passed=True,all_query_heads=True,local_indices_only=True,
                    local_tokens=self.payload['local_tokens'],actual_generation=result,
                    static_full_16_steps=self.payload['static_generation_visibility'])

    def close(self):
        import ppr_sparse_reader as reader
        if reader.gathered_attention is self.wrapped:reader.gathered_attention=self.original
        for hook in self.hooks:hook.remove()
