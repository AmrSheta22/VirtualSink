"""Independent next-token alignment audit for semantic answer scoring."""
import torch
from test_semantic_memory import model
from virtualsink.uptraining.semantic_training import nll

@torch.no_grad()
def test_answer_nll_matches_token_by_token_teacher_forcing():
    m=model().eval();features=m.features(torch.tensor([[1,2,3,4,5,6]]));state=m.query_state([m.write(features)])
    encode=lambda s:[7,8] if s.startswith(' ') else [1,2,3]
    actual=nll(m,encode,'Question:','answer',state)
    output=m(torch.tensor([[1,2,3]]),state)
    first=torch.nn.functional.cross_entropy(m.base.lm_head(output.hidden[:,-1]),torch.tensor([7]))
    second=m(torch.tensor([[7]]),output.state)
    last=torch.nn.functional.cross_entropy(m.base.lm_head(second.hidden[:,-1]),torch.tensor([8]))
    torch.testing.assert_close(actual,(first+last)/2,rtol=1e-5,atol=1e-6)
