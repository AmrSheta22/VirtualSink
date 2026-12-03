from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from qg_swa.attention import BlockStore, GroupReader, Layout, Policy, local_attention, rotary_tables
from qg_swa.data import LOCAL_CONTEXT, Example
from qg_swa.model import AdaptedQwen
from qg_swa.study import (
    calibrate_rollout, gate_utility_teacher, load_frozen_reader, matched_random, train, utility_labels,
    validate_continuation,
)


def inputs(length=21):
    rng = torch.Generator().manual_seed(42)
    q = torch.randn(2, length, 2, 3, 8, generator=rng)
    k = torch.randn(2, length, 2, 8, generator=rng)
    v = torch.randn(2, length, 2, 8, generator=rng)
    return q, k, v, *rotary_tables(length, 8, 10000, q)


def test_swa_equals_independent_reference():
    q, k, v, _, _ = inputs()
    actual = local_attention(q, k, v, 5, 4)
    reference = []
    for p in range(q.shape[1]):
        left = max(0, p - 4)
        keys = k[:, left:p + 1].transpose(1, 2)
        values = v[:, left:p + 1].transpose(1, 2)
        weights = (q[:, p] @ keys.transpose(-1, -2) / 8 ** 0.5).softmax(-1)
        reference.append(weights @ values)
    torch.testing.assert_close(actual, torch.stack(reference, dim=1))


def test_all_closed_never_constructs_cold_store_and_matches_swa():
    reader = GroupReader(2, 8, Layout(5, 4, 2, 4), 0.2)
    args = inputs()
    pure, _, _ = reader(*args, Policy("pure"))
    with patch("qg_swa.attention.BlockStore", side_effect=AssertionError("Cold store accessed")):
        closed, _, trace = reader(
            *args, Policy("gated", threshold=torch.full((2,), torch.inf), trace=True)
        )
    assert torch.equal(pure, closed)
    assert not trace.opened.any() and not trace.block_reads.any() and not trace.block_scores.any()
    assert trace.host_bytes == 0


def test_actual_fetches_are_causal_and_outside_window():
    layout = Layout(5, 4, 2, 4)
    reader = GroupReader(2, 8, layout, 0.2)
    captured = []
    fetch = BlockStore.fetch

    def record(store, batch, group, selected):
        captured.append(selected)
        return fetch(store, batch, group, selected)

    with patch.object(BlockStore, "fetch", record):
        _, _, trace = reader(*inputs(), Policy("always", trace=True))
    assert not trace.opened[:, :8].any()
    for count, selected in enumerate(captured, start=1):
        first_q = layout.first_retrieval + (count - 1) * layout.block
        last_k = (selected + 1) * layout.block - 1
        assert (last_k < first_q - layout.window + 1).all()
        assert (trace.block_scores[:, first_q, :] == count).all()
        assert (trace.block_reads[:, first_q, :] == min(count, layout.top_k)).all()


def test_representative_scores_match_independent_token_max_when_each_section_is_one_key():
    q, k, v, _, _ = inputs()
    store = BlockStore(k, v, k, blocks=4, block_size=4, offload=False, descriptor="representatives")
    batches = torch.tensor([0, 1])
    groups = torch.tensor([1, 0])
    query = torch.nn.functional.normalize(q[batches, 15, groups].mean(dim=1), dim=-1)
    actual = store.score(batches, groups, query, eligible=2)
    expected = []
    for row, (example, group) in enumerate(zip(batches, groups)):
        keys = torch.nn.functional.normalize(k[example, :8, group], dim=-1)
        hits = (keys @ query[row]).reshape(2, 4).amax(dim=1)
        expected.append(hits * query.shape[-1] ** 0.5)
    torch.testing.assert_close(actual, torch.stack(expected))


def test_head_max_is_the_maximum_of_independent_query_head_scores():
    q, k, v, _, _ = inputs()
    batches = torch.tensor([0, 1])
    groups = torch.tensor([1, 0])
    queries = torch.nn.functional.normalize(q[batches, 15, groups], dim=-1)
    for descriptor in ("envelope", "representatives"):
        store = BlockStore(k, v, k, 4, 4, False, descriptor)
        scores = store.score(batches, groups, queries, eligible=2)
        separate = [store.score(batches, groups, head, eligible=2) for head in queries.unbind(1)]
        torch.testing.assert_close(scores, torch.stack(separate).amax(dim=0))


def test_logits_are_causal_for_both_routing_spaces():
    for post in (False, True):
        reader = GroupReader(2, 8, Layout(5, 4, 2, 4, post), 0.2)
        q, k, v, cos, sin = inputs()
        policy = Policy("always")
        full, _, _ = reader(q, k, v, cos, sin, policy)
        cutoff = 16
        prefix, _, _ = reader(
            q[:, :cutoff], k[:, :cutoff], v[:, :cutoff], cos[:cutoff], sin[:cutoff], policy
        )
        torch.testing.assert_close(full[:, :cutoff], prefix)


def test_task_loss_propagates_to_gate_and_router():
    reader = GroupReader(2, 8, Layout(5, 4, 2, 4), 0.2)
    states, _, _ = reader(*inputs(), Policy("train", budget=0.2))
    states[:, -2:].square().mean().backward()
    for parameter in (reader.gate_weight, reader.route_scale):
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_oracle_uses_only_causally_available_labeled_blocks():
    reader = GroupReader(2, 8, Layout(5, 4, 2, 4), 0.2)
    targets = torch.full((2, 21), -1)
    targets[:, 7] = 0
    targets[:, 8] = 1
    targets[:, 13] = 1
    targets[:, 16] = 0
    _, _, trace = reader(*inputs(), Policy("oracle", trace=True), targets)
    assert not trace.opened[:, :13].any()
    assert trace.opened.sum() == 8
    assert torch.equal(trace.opened, trace.hits)


def test_joint_attention_uses_the_exact_local_and_remote_normalizers():
    for positions in ("original", "rebase"):
        layout = Layout(5, 4, 10, 4, fusion="joint", retrieval_positions=positions)
        reader = GroupReader(2, 8, layout, 0.2)
        q, k, v, cos, sin = inputs()
        states, _, _ = reader(q * 0, k * 0, v, cos, sin, Policy("always"))
        for position in (8, 12, 16, 20):
            expected = v[:, :position + 1].mean(dim=1).unsqueeze(2).expand(-1, -1, 3, -1)
            torch.testing.assert_close(states[:, position], expected)


def test_hard_stage_exploration_exercises_router_with_gate_below_threshold():
    reader = GroupReader(2, 8, Layout(5, 4, 2, 4, fusion="joint"), 0.2)
    states, _, trace = reader(
        *inputs(length=80), Policy(
            "train", hard_fraction=1.0, exploration=0.9, trace=True,
        )
    )
    states.square().mean().backward()
    assert (trace.logits < 0).all()
    assert 0 < trace.opened.sum() < 2 * (80 - reader.layout.first_retrieval) * 2
    assert reader.route_scale.grad.abs().sum() > 0


def test_local_needle_supervision_trains_gate_to_close():
    reader = GroupReader(2, 8, Layout(5, 4, 2, 4), 0.2)
    targets = torch.full((2, 21), -1)
    targets[:, 16:] = LOCAL_CONTEXT
    _, auxiliary, trace = reader(
        *inputs(), Policy("train", hard_fraction=1, trace=True), targets,
    )
    auxiliary.backward()
    assert not trace.opened.any()
    assert (reader.gate_bias.grad > 0).all()


def test_random_matches_learned_counts_independently_per_group():
    reader = GroupReader(2, 8, Layout(5, 4, 2, 4), 0.2)
    with torch.no_grad():
        reader.gate_weight.fill_(0.4)
    args = inputs(length=80)
    _, _, gate = reader(*args, Policy("gated", threshold=torch.tensor([-1.4, -1.6]), trace=True))
    mask = matched_random([gate], reader.layout.first_retrieval, np.random.default_rng(9))[0]
    _, _, random = reader(*args, Policy("random", mask=mask, trace=True))
    assert torch.equal(gate.opened.sum(1), random.opened.sum(1))
    assert not torch.equal(gate.opened, random.opened)


def small_qwen():
    cfg = Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "eager"
    return Qwen2ForCausalLM(cfg)


def test_frozen_reader_transfer_preserves_gate_initialization_and_only_trains_gates():
    layout = Layout(5, 4, 2, 4, fusion="joint")
    student = AdaptedQwen(small_qwen(), layout, 0.1)
    donor = AdaptedQwen(small_qwen(), layout, 0.2)
    settings = {
        "model": "snapshot", "revision": None, "train": ["train.npy"], "length": 21,
        "window": 5, "block": 4, "top_k": 2, "local_chunk": 4,
        "fusion": "joint", "retrieval_positions": "original",
        "descriptor": "envelope", "routing_query": "mean",
    }
    gate = student.readers[0].gate_bias.detach().clone()
    checkpoint = {
        "identity": {**settings, "arm": "always", "steps": 2},
        "step": 2, "model": donor.experiment_state(),
    }
    load_frozen_reader(student, checkpoint, settings)
    assert torch.equal(student.readers[0].gate_bias, gate)
    torch.testing.assert_close(
        student.base.model.layers[0].self_attn.q_proj.weight,
        donor.base.model.layers[0].self_attn.q_proj.weight,
    )
    _, projections = student.trainable_parameters(True, True, freeze_reader=True)
    assert not projections
    ids = torch.arange(21).reshape(1, -1)
    hidden, aux, _ = student(ids, Policy("train", budget=0.1), checkpoint_layers=True)
    (hidden[:, -4:, 0].square().mean() + aux).backward()
    for name, param in student.named_parameters():
        assert (param.grad is not None) == (name.split(".")[-1].startswith("gate_"))


def test_rollout_calibration_recovers_budget_on_gated_states():
    torch.manual_seed(143)
    model = AdaptedQwen(small_qwen(), Layout(5, 4, 2, 4, fusion="joint"), 0.25).eval()
    with torch.no_grad():
        for reader in model.readers:
            reader.gate_weight.normal_(std=0.1)
    examples = [
        Example(torch.arange(21) + 21 * i, torch.zeros(20, dtype=torch.bool), torch.full((21,), -1))
        for i in range(3)
    ]
    thresholds = calibrate_rollout(model, examples, "cpu", 0.25)
    counts = torch.zeros(len(model.readers), model.groups, dtype=torch.long)
    for example in examples:
        with torch.no_grad():
            _, _, trace = model(
                example.ids[:-1].unsqueeze(0), Policy("gated", threshold=thresholds, trace=True)
            )
        counts += torch.stack([layer.opened.sum(dim=(0, 1)) for layer in trace])
    assert torch.equal(counts, torch.full_like(counts, 9))


def test_utility_labels_select_only_beneficial_eligible_reads_within_group_budget():
    gradient = torch.tensor([[[[-99.0], [-4.0], [1.0], [-3.0], [0.0], [-5.0]]]])
    selected = utility_labels(gradient, first=1, budget=0.4).flatten()
    assert selected.tolist() == [False, True, False, False, False, True]
    assert not utility_labels(gradient.abs(), first=1, budget=0.4).any()


def test_teacher_backpropagates_through_read_strengths_without_changing_gate_parameters():
    torch.manual_seed(4)
    model = AdaptedQwen(small_qwen(), Layout(5, 4, 2, 5, fusion="joint"), 0.2)
    model.trainable_parameters(True, True, freeze_reader=True)
    ids = torch.arange(21).reshape(1, -1)
    labels = torch.arange(1, 22)
    selected = gate_utility_teacher(
        model, ids, labels, torch.arange(13, 21), text_count=4, answer_weight=2, budget=0.2
    )
    assert selected.any()
    assert not selected[:, :, :model.layout.first_retrieval].any()
    assert selected.sum(dim=2).max() <= 2
    assert all(param.grad is None for param in model.parameters())


def test_continuation_matches_uninterrupted_gate_updates(tmp_path):
    torch.manual_seed(21)
    initial = AdaptedQwen(small_qwen(), Layout(5, 4, 2, 5, fusion="joint"), 0.2)
    full, parent, resumed = (deepcopy(initial) for _ in range(3))
    corpus = [np.arange(21)]

    def example(sequence, rng, split, insert, placement):
        ids = torch.from_numpy(sequence)
        targets = torch.full_like(ids, -1)
        return Example(ids, torch.zeros(20, dtype=torch.bool), targets)

    task = SimpleNamespace(example=example)
    args = SimpleNamespace(
        frozen_reader_checkpoint="donor", continue_training_from=None,
        adapter_lr=0.002, projection_lr=0.00002, steps=4, seed=1730, warmup=0,
        anneal=1, train_gate_calibrate_every=0, train_near_controls=False, device="cpu",
        train_tokens=8, gate_utility_teacher=True, answer_weight=3, train_gate_explore=0.1,
        teacher_block_warmup=False, save_every=2,
    )
    folders = [tmp_path / name for name in ("full", "parent", "resumed")]
    for folder in folders:
        folder.mkdir()
    settings = {"arm": "pre20", "seed": args.seed}
    train(args, full, corpus, task, "pre20", folders[0], {**settings, "steps": 4})
    args.steps = 2
    train(args, parent, corpus, task, "pre20", folders[1], {**settings, "steps": 2})
    args.steps = 4
    args.continue_training_from = folders[1] / "checkpoint.pt"
    saved = torch.load(args.continue_training_from, map_location="cpu", weights_only=True)
    with pytest.raises(ValueError, match="seed"):
        validate_continuation(saved, {**settings, "seed": 1731, "steps": 4})
    train(args, resumed, corpus, task, "pre20", folders[2], {**settings, "steps": 4})
    for name, weight in full.experiment_state().items():
        assert torch.equal(weight, resumed.experiment_state()[name]), name


def test_qwen_backbone_matches_hugging_face_when_window_covers_prefix():
    base = small_qwen().eval()
    model = AdaptedQwen(base, Layout(32, 4, 2, 5), budget=0.2)
    ids = torch.arange(21).reshape(1, -1)
    with torch.no_grad():
        hidden, _, _ = model(ids, Policy("pure"))
        expected = base(ids, use_cache=False).logits
        torch.testing.assert_close(base.lm_head(hidden), expected, rtol=1e-5, atol=1e-6)


def test_checkpointed_backwards_updates_only_intended_parameters():
    model = AdaptedQwen(small_qwen(), Layout(5, 4, 2, 5), budget=0.2)
    model.trainable_parameters(tune_projections=False, train_gate=True)
    ids = torch.arange(21).reshape(1, -1)
    hidden, aux, _ = model(ids[:, :-1], Policy("train"), checkpoint_layers=True)
    losses, _ = model.token_losses(hidden[0, -4:], ids[0, -4:], checkpoint_logits=True)
    (losses.mean() + aux).backward()
    assert model.readers[0].gate_weight.grad.abs().sum() > 0
    assert model.readers[0].route_scale.grad.abs().sum() > 0
    assert all(param.grad is None for param in model.base.parameters())
