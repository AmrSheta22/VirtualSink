"""Timing-only oracle intervention and observational read-budget accounting."""
from collections import defaultdict

CONDITIONS=('B','D')
UPPER=tuple(range(16,24))
MIDDLE=tuple(range(8,16))


class ScheduleGuard:
    """Check the actual kernel's remote argument in every inference phase."""
    def __init__(self,model,state):
        import ppr_sparse_reader as reader
        self.state=state;self.layer=None;self.reset()
        self.hooks=[layer.self_attn.register_forward_pre_hook(self.set_layer) for layer in model.model.layers]
        self.original=reader.gathered_attention
        def wrapped(*args,**kwargs):
            positions=kwargs.get('positions',args[5] if len(args)>5 else None)
            remote=kwargs.get('remote',args[7] if len(args)>7 else None)
            self.check(positions,remote)
            return self.original(*args,**kwargs)
        self.wrapped=wrapped;reader.gathered_attention=wrapped

    def set_layer(self,module,args):self.layer=module.layer_idx

    def reset(self):
        self.tokens=defaultdict(lambda:defaultdict(int));self.remote_tokens=defaultdict(lambda:defaultdict(int))

    def check(self,positions,remote):
        import torch
        if self.layer is None:raise ValueError('missing schedule layer identity')
        target=bool((positions>=self.state.question_start).all())
        before=bool((positions<self.state.question_start).all())
        if not (target or before):raise ValueError('mixed context/question forward')
        active=target and self.state.arm!='local' and self.state.first_layer<=self.layer<self.state.last_layer
        if active!=(remote is not None):raise ValueError('actual remote read outside intended schedule, or missing active read')
        self.tokens[self.state.phase][self.layer]+=len(positions)
        if active:
            if remote.shape[-1]!=2 or len(set(self.state.evidence))!=2:raise ValueError('two unique global blocks required')
            expected=torch.tensor(self.state.evidence,device=remote.device)
            if not bool((remote==expected).all()):raise ValueError('kernel received different oracle blocks across queries/heads')
            self.remote_tokens[self.state.phase][self.layer]+=len(positions)

    def finish(self,query_start,query_tokens,candidate_tokens,generated_tokens,layers=24):
        active=list(range(self.state.first_layer,self.state.last_layer))
        if len(active)!=8:raise ValueError('eight reading layers required')
        expected=dict(context=query_start,question=query_tokens,candidate=candidate_tokens,generation=generated_tokens-1)
        summaries={}
        for phase,count in expected.items():
            counts={str(i):self.tokens[phase].get(i,0) for i in range(layers)}
            remote={str(i):self.remote_tokens[phase].get(i,0) for i in range(layers)}
            if any(v!=count for v in counts.values()):raise ValueError('missing or duplicate per-layer forward accounting')
            for i in range(layers):
                if remote[str(i)]!=(count if phase!='context' and i in active else 0):raise ValueError('remote budget mismatch')
            summaries[phase]=dict(layer_query_counts=counts,remote_layer_query_counts=remote,
                                  remote_block_reads=2*sum(remote.values()),remote_key_vectors=64*sum(remote.values()))
        if set(self.tokens)-set(expected):raise ValueError('unexpected inference phase')
        return dict(passed=True,active_layers=active,global_blocks=2,remote_block_reads_per_postcontext_query=16,
            remote_key_vectors_per_postcontext_query=512,phases=summaries,
            total_remote_block_reads=sum(x['remote_block_reads'] for x in summaries.values()),
            scope='Per-query layer-block budget fixed; total reads also reflect actual generated length and are reported separately')

    def close(self):
        import ppr_sparse_reader as reader
        if reader.gathered_attention is self.wrapped:reader.gathered_attention=self.original
        for hook in self.hooks:hook.remove()


def middle_fixture(model,pairs):
    """Same non-scientific fixture as the historical port; schedule 8..15."""
    import torch
    from ppr_hf_reference import HFDecoder
    from ppr_sparse_reader import ReaderState,install_reader
    state=ReaderState(first_layer=8,last_layer=16)
    install_reader(model,pairs,state);guard=ScheduleGuard(model,state)
    try:
        state.reset('local',256,(0,1),(1,33));state.phase='context'
        base=HFDecoder(model);base.run([(137*i+19)%10000+100 for i in range(256)])
        state.reset('oracle',256,(0,1),(1,33));parallel=base.fork().run([43,44,45],True)
        state.reset('oracle',256,(0,1),(1,33));fork=base.fork()
        for token in (43,44,45):cached=fork.run([token],True)
        torch.testing.assert_close(cached,parallel,atol=1e-4,rtol=1e-4)
        # Both packed and cached fixture paths are intentionally counted here.
        if any(guard.remote_tokens['context'].values()):raise ValueError('fixture prefill used remote reads')
        actual={i for i,n in guard.remote_tokens['question'].items() if n}
        if actual!=set(MIDDLE):raise ValueError('fixture did not exercise all and only middle eight layers')
        return parallel.detach().cpu().numpy(),float((cached-parallel).abs().max())
    finally:guard.close()
