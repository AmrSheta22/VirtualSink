"""Query probes must not modify the carried pre-query memory state."""
import torch
from test_block_memory import tiny

@torch.no_grad()
def test_query_branch_preserves_carried_state():
    model=tiny().eval()
    state=model(torch.randint(0,23,(8,12))).state
    before=[[t.clone() for t in s.tensors()] for s in state.layers]
    query=torch.randint(0,23,(8,3))
    first=model(query,state).hidden
    model(query,state,read_memory=False)
    again=model(query,state).hidden
    torch.testing.assert_close(first,again,rtol=0,atol=0)
    for layer,old in zip(state.layers,before):
        for value,expected in zip(layer.tensors(),old):
            torch.testing.assert_close(value,expected,rtol=0,atol=0)
