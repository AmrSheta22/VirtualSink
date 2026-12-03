import argparse
import hashlib
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from transformers import AutoTokenizer

from .attention import Layout, Policy, rotary_tables
from .data import UNKNOWN_CONTEXT, Corpus, Passkeys
from .model import AdaptedQwen


ARMS = {
    "always": (0.20, False),
    "always_post": (0.20, True),
    "pre20": (0.20, False),
    "pre10": (0.10, False),
    "post20": (0.20, True),
}
ALWAYS_ARMS = {"always", "always_post"}
GATED_ARMS = {"pre10", "pre20", "post20"}
MODEL = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def save_checkpoint(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_continuation(saved, identity):
    parent = saved["identity"]
    allowed = {"output", "steps", "continue_training_from", "continuation_sha256"}
    changes = sorted(
        key for key in (parent.keys() | identity.keys()) - allowed
        if parent.get(key) != identity.get(key)
    )
    if changes:
        raise ValueError(f"Continuation changes study settings: {', '.join(changes)}")
    if not 0 < saved["step"] == parent["steps"] < identity["steps"]:
        raise ValueError("Continuation requires a completed checkpoint and a higher update count")
    if len(saved["history"]) != saved["step"] or saved["history"][-1]["step"] != saved["step"]:
        raise ValueError("Continuation checkpoint has an incomplete training history")


def load_frozen_reader(model, checkpoint, current):
    identity = checkpoint["identity"]
    expected_arm = "always_post" if model.layout.post_rope else "always"
    if identity["arm"] != expected_arm or identity.get("test") or checkpoint["step"] != identity["steps"]:
        raise ValueError("Frozen reader must come from a completed, development-only unconditional run")
    defaults = {"descriptor": "envelope", "routing_query": "mean"}
    for setting in (
        "model", "revision", "train", "length", "window", "block", "top_k", "local_chunk",
        "fusion", "retrieval_positions", "descriptor", "routing_query",
    ):
        if identity.get(setting, defaults.get(setting)) != current[setting]:
            raise ValueError(f"Frozen reader differs in {setting}")
    names = {name for name in model.experiment_parameters() if not name.split(".")[-1].startswith("gate_")}
    weights = checkpoint["model"]
    missing = names - weights.keys()
    if missing:
        raise ValueError(f"Frozen reader lacks weights for {sorted(missing)}")
    model.load_state_dict({name: weights[name] for name in names}, strict=False)


def matched_random(traces, first, rng):
    masks = []
    for trace in traces:
        observed = trace.opened.cpu()
        mask = torch.zeros_like(observed)
        for batch in range(observed.shape[0]):
            for group in range(observed.shape[2]):
                available = observed.shape[1] - first
                count = int(observed[batch, first:, group].sum())
                selected = rng.choice(available, count, replace=False) + first
                mask[batch, selected, group] = True
        masks.append(mask)
    return torch.stack(masks)


def batch(example, device):
    ids = example.ids.to(device)
    return ids[:-1].unsqueeze(0), ids[1:], example.targets[:-1].to(device).unsqueeze(0)


def sampled_losses(model, hidden, labels, positions, text_count):
    losses, _ = model.token_losses(hidden[0, positions], labels[positions], checkpoint_logits=True)
    lm_loss = losses[:text_count].mean()
    recall_loss = losses[text_count:].mean() if text_count < len(losses) else lm_loss.new_zeros(())
    return lm_loss, recall_loss


def utility_labels(gradient, first, budget):
    labels = torch.zeros_like(gradient, dtype=torch.bool)
    utility = -gradient[:, :, first:]
    width = utility.shape[2]
    if width:
        values, positions = utility.topk(max(1, int(width * budget)), dim=2)
        labels[:, :, first:].scatter_(2, positions, values > 0)
    return labels


def gate_utility_teacher(model, ids, labels, positions, text_count, answer_weight, budget):
    strength = torch.ones(
        len(model.readers), *ids.shape, model.groups, device=ids.device, requires_grad=True
    )
    hidden, _, _ = model(
        ids, Policy(mode="always", read_strength=strength), checkpoint_layers=True
    )
    text, answer = sampled_losses(model, hidden, labels, positions, text_count)
    (text + answer_weight * answer).backward()
    if strength.grad is None or not torch.isfinite(strength.grad).all():
        raise RuntimeError("Missing or nonfinite read-utility gradient")
    return utility_labels(strength.grad, model.layout.first_retrieval, budget)


def train(args, model, corpus, task, arm, output, identity):
    always = arm in ALWAYS_ARMS
    freeze_reader = args.frozen_reader_checkpoint is not None
    adapters, projections = model.trainable_parameters(True, train_gate=not always, freeze_reader=freeze_reader)
    optimizer = torch.optim.AdamW([
        {"params": adapters, "lr": args.adapter_lr},
        {"params": projections, "lr": args.projection_lr},
    ], weight_decay=0)
    checkpoint = output / "checkpoint.pt"
    first_step, history = 0, []
    threshold = None
    resuming = checkpoint.exists()
    source = checkpoint if resuming else args.continue_training_from
    if source is not None:
        saved = torch.load(source, map_location="cpu", weights_only=True)
        if not resuming:
            validate_continuation(saved, identity)
        elif saved["identity"] != identity:
            raise ValueError(f"Settings differ from the existing checkpoint at {checkpoint}")
        model.load_state_dict(saved["model"], strict=False)
        optimizer.load_state_dict(saved["optimizer"])
        first_step, history = saved["step"], saved["history"]
        if saved.get("training_threshold") is not None:
            threshold = saved["training_threshold"].to(args.device)
        del saved
        print(json.dumps({"arm": arm, "resumed_after_step": first_step, "checkpoint": str(source)}), flush=True)

    model.train()
    for step in range(first_step, args.steps):
        started = monotonic()
        rng = np.random.default_rng([args.seed, step])
        torch.manual_seed(args.seed + step)
        warm = step < args.warmup
        for param in projections:
            param.requires_grad_(not warm)
        anneal = min(1.0, max(0.0, (step - args.warmup + 1) / args.anneal))
        if (
            not always and args.train_gate_calibrate_every and not warm
            and (step - args.warmup) % args.train_gate_calibrate_every == 0
        ):
            train_cases = eval_cases(corpus, task, "train", 1, args.seed + 66917)
            model.eval()
            threshold = calibrate(model, train_cases, args, ARMS[arm][0])
            model.train()
        sequence = corpus[int(rng.integers(len(corpus)))]
        placement = "near" if args.train_near_controls and step % 4 == 3 else "far"
        insert = step % 2 == 0 or placement == "near"
        example = task.example(sequence, rng, "train", insert=insert, placement=placement)
        ids, labels, targets = batch(example, args.device)
        answer = example.answer.nonzero().flatten().to(args.device)
        text_positions = example.answer.logical_not().nonzero().flatten().numpy()
        sampled = rng.choice(text_positions, min(args.train_tokens, len(text_positions)), replace=False)
        positions = torch.cat((torch.as_tensor(sampled, device=args.device), answer))
        optimizer.zero_grad(set_to_none=True)
        teacher = None
        if args.gate_utility_teacher:
            teacher = gate_utility_teacher(
                model, ids, labels, positions, len(sampled), args.answer_weight, ARMS[arm][0]
            )
        hidden, auxiliary, _ = model(
            ids,
            Policy(
                mode="train_always" if always else "train",
                budget=ARMS[arm][0],
                temperature=1.5 - anneal,
                hard_fraction=anneal,
                exploration=args.train_gate_explore,
                threshold=threshold,
                teacher_block=warm and args.teacher_block_warmup,
                gate_teacher=teacher,
            ),
            targets,
            checkpoint_layers=True,
        )
        lm_loss, recall_loss = sampled_losses(model, hidden, labels, positions, len(sampled))
        loss = lm_loss + args.answer_weight * recall_loss + auxiliary
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss at step {step + 1}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(adapters + projections, 1.0, error_if_nonfinite=True)
        optimizer.step()
        entry = {
            "step": step + 1,
            "phase": "gate_only" if freeze_reader else ("frozen_backbone" if warm else "tune_query_output"),
            "hard_fraction": anneal,
            "example": placement if insert else "text",
            "text_nll": lm_loss.item(),
            "answer_nll": recall_loss.item() if answer.numel() else None,
            "auxiliary_loss": auxiliary.item(),
            "gradient_norm": norm.item(),
            "seconds": round(monotonic() - started, 2),
        }
        if teacher is not None:
            entry["teacher_open_rate_eligible"] = (
                teacher[:, :, model.layout.first_retrieval:].float().mean().item()
            )
        if step in {0, args.warmup}:
            for name in ("gate_weight", "route_scale"):
                gradients = [getattr(reader, name).grad for reader in model.readers]
                entry[f"{name}_gradient_max"] = max(
                    (grad.abs().max().item() for grad in gradients if grad is not None),
                    default=0.0,
                )
        history.append(entry)
        print(json.dumps({"arm": arm, **entry}), flush=True)
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            save_checkpoint(checkpoint, {
                "identity": identity,
                "model": model.experiment_state(),
                "optimizer": optimizer.state_dict(),
                "step": step + 1,
                "history": history,
                "training_threshold": None if threshold is None else threshold.cpu(),
            })
            write_json(output / "training.json", history)


@torch.no_grad()
def calibrate(model, cases, args, budget):
    if getattr(args, "gate_calibration", "swa") == "rollout":
        return calibrate_rollout(model, cases, args.device, budget)
    first = model.layout.first_retrieval
    collected = []
    for example in cases:
        ids, _, _ = batch(example, args.device)
        _, _, traces = model(ids, Policy(mode="calibrate", trace=True))
        collected.append(torch.stack([trace.logits[0, first:].cpu() for trace in traces]))
    values = torch.cat(collected, dim=1)
    thresholds = np.quantile(values.numpy(), 1 - budget, axis=1)
    return torch.as_tensor(thresholds, dtype=torch.float32, device=args.device)


@torch.no_grad()
def calibrate_rollout(model, cases, device, budget):
    first = model.layout.first_retrieval
    embeddings = model.base.model.embed_tokens
    hidden = [embeddings(case.ids[:-1].to(device).unsqueeze(0)) for case in cases]
    cos, sin = rotary_tables(hidden[0].shape[1], model.dim, model.base.config.rope_theta, hidden[0])
    thresholds = []
    for layer, reader in zip(model.base.model.layers, model.readers):
        logits = []
        for state in hidden:
            query = model.group_queries(layer.self_attn, layer.input_layernorm(state))
            pooled = torch.nn.functional.normalize(query.float().mean(dim=3), dim=-1)
            logits.append(reader.gate_logits(pooled)[0, first:].cpu())
        values = torch.cat(logits).numpy()
        cutoff = torch.as_tensor(np.quantile(values, 1 - budget, axis=0), dtype=torch.float32, device=device)
        thresholds.append(cutoff)
        policy = Policy("gated", threshold=cutoff)
        hidden = [model._layer(state, layer, reader, cos, sin, policy, None)[0] for state in hidden]
    return torch.stack(thresholds)


def counts(model, example, traces):
    first = model.layout.first_retrieval
    length = len(example.ids) - 1
    positions = torch.arange(length)
    eligible = positions >= first
    query = (example.targets[:-1] != UNKNOWN_CONTEXT) & ~example.answer
    stats = []
    for trace in (traces or [None] * len(model.readers)):
        zeros = torch.zeros(length, model.groups, dtype=torch.long)
        opened = zeros if trace is None else trace.opened[0].cpu()
        reads = zeros if trace is None else trace.block_reads[0].cpu()
        scores = zeros if trace is None else trace.block_scores[0].cpu()
        hits = zeros if trace is None else trace.hits[0].cpu()
        row = {}
        for name, types in (
            ("all", torch.ones(length, dtype=torch.bool)),
            ("text", ~(query | example.answer)),
            ("query", query),
            ("answer", example.answer),
        ):
            use = eligible & types
            candidates = ((positions - first) // model.layout.block + 1)[use]
            possible = int(candidates.clamp_max(model.layout.top_k).sum()) * model.groups
            possible_queries = int(use.sum()) * model.groups
            row[name] = {
                "decisions": int(types.sum()) * model.groups,
                "eligible": possible_queries,
                "opened": int(opened[use].sum()),
                "executed_scores": int(scores[use].sum()),
                "skipped_scores": int(candidates.sum()) * model.groups - int(scores[use].sum()),
                "executed_reads": int(reads[use].sum()),
                "skipped_reads": possible - int(reads[use].sum()),
                "needle_hits": int(hits[use].sum()),
            }
        row["host_kv_read_bytes"] = 0 if trace is None else trace.host_bytes
        stats.append(row)
    return stats


@torch.no_grad()
def score(model, example, args, policy):
    ids, labels, targets = batch(example, args.device)
    hidden, _, traces = model(ids, policy, targets)
    recall = bool(example.answer.any())
    indices = (
        example.answer.nonzero().flatten().to(args.device)
        if recall else torch.arange(0, len(labels), args.ppl_stride, device=args.device)
    )
    losses, predictions = model.token_losses(
        hidden[0, indices], labels[indices], predictions=recall
    )
    record = {
        "kind": "passkey" if recall else "text",
        "tokens": len(indices),
        "nll_sum": losses.double().sum().item(),
        "exact": bool((predictions == labels[indices]).all()) if recall else None,
        "source": example.source,
        "needle_start": example.needle_start,
        "layers": counts(model, example, traces),
    }
    return record, traces


def aggregate(records, first, layout):
    text = [row for row in records if row["kind"] == "text"]
    keys = [row for row in records if row["kind"] == "passkey"]
    text_tokens = sum(row["tokens"] for row in text)
    layer_stats = []
    for matching in zip(*(row["layers"] for row in records)):
        layer = {"host_kv_read_bytes": sum(item["host_kv_read_bytes"] for item in matching)}
        for token_type in ("all", "text", "query", "answer"):
            totals = {
                key: sum(item[token_type][key] for item in matching)
                for key in matching[0][token_type]
            }
            totals["open_rate_eligible"] = totals["opened"] / max(1, totals["eligible"])
            totals["open_rate_all"] = totals["opened"] / max(1, totals["decisions"])
            layer[token_type] = totals
        layer_stats.append(layer)
    opened = sum(layer["all"]["opened"] for layer in layer_stats)
    eligible = sum(layer["all"]["eligible"] for layer in layer_stats)
    nll = sum(row["nll_sum"] for row in text) / text_tokens
    return {
        "layout": asdict(layout),
        "first_retrieval_position": first,
        "perplexity": math.exp(nll),
        "text_nll": nll,
        "text_tokens": text_tokens,
        "text_cases": len(text),
        "passkey_exact": sum(row["exact"] for row in keys),
        "passkey_cases": len(keys),
        "passkey_accuracy": sum(row["exact"] for row in keys) / len(keys),
        "passkey_nll": sum(row["nll_sum"] for row in keys) / sum(row["tokens"] for row in keys),
        "open_rate_eligible": opened / eligible,
        "layers": layer_stats,
    }


def evaluate(model, test, args, arm, threshold, output):
    first = model.layout.first_retrieval
    modes = ("pure",) if arm == "pure" else (("always",) if arm in ALWAYS_ARMS else (
        "gated", "random", "always", "pure"
    ))
    records = {mode: [] for mode in modes}
    offload = not args.device_kv
    for index, example in enumerate(test):
        learned = None
        for mode in modes:
            mask = None
            if mode == "random":
                rng = np.random.default_rng([args.seed, 72_031, index])
                mask = matched_random(learned, first, rng)
            policy = Policy(
                mode=mode, threshold=threshold if mode == "gated" else None,
                mask=mask, trace=True, offload=offload,
            )
            result, traces = score(model, example, args, policy)
            result["case"] = index
            if mode == "gated":
                learned = traces
            if mode == "random":
                for learned_layer, random_layer in zip(learned, traces):
                    if not torch.equal(learned_layer.opened.sum(1), random_layer.opened.sum(1)):
                        raise RuntimeError("Random gate failed to match the learned group counts")
            records[mode].append(result)
        print(f"Evaluated {arm} case {index + 1}/{len(test)}", flush=True)
    results = {mode: aggregate(rows, first, model.layout) for mode, rows in records.items()}
    write_json(output / "evaluation.json", {"summary": results, "cases": records})
    return results


def assessment(swa, always, gated, random):
    return {
        "at_most_25pct_open_eligible": gated["open_rate_eligible"] <= 0.25,
        "within_5pp_of_unconditional_recall": (
            gated["passkey_accuracy"] >= always["passkey_accuracy"] - 0.05
        ),
        "within_0_02_nats_of_unconditional": gated["text_nll"] <= always["text_nll"] + 0.02,
        "higher_recall_than_matched_random": gated["passkey_accuracy"] > random["passkey_accuracy"],
        "lower_nll_than_matched_random": gated["text_nll"] < random["text_nll"],
        "recall_delta_vs_pure": gated["passkey_accuracy"] - swa["passkey_accuracy"],
        "nll_delta_vs_pure": gated["text_nll"] - swa["text_nll"],
    }


def eval_cases(corpus, task, split, count, seed):
    if len(corpus) < 2 * count:
        raise ValueError(f"{split} needs {2 * count} disjoint context windows, found {len(corpus)}")
    rng = np.random.default_rng(seed)
    choices = rng.choice(len(corpus), 2 * count, replace=False)
    cases = []
    for index, choice in enumerate(choices):
        sequence = corpus[int(choice)]
        example = task.example(sequence, rng, split, insert=index >= count)
        example.source = {
            **corpus.location(int(choice)),
            "background_sha256": hashlib.sha256(sequence.astype("<i8", copy=False).tobytes()).hexdigest(),
        }
        cases.append(example)
    return cases


def parser():
    p = argparse.ArgumentParser(description="Standalone QG-SWA uptraining and evaluation")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default=None)
    p.add_argument("--train", type=Path, nargs="+", required=True)
    p.add_argument("--dev", type=Path, nargs="+", required=True)
    evaluation = p.add_mutually_exclusive_group(required=True)
    evaluation.add_argument("--development-eval", type=Path, nargs="+")
    evaluation.add_argument("--test", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=("pure", *ARMS), default=("pure", "always", "pre20", "pre10", "post20"))
    p.add_argument("--length", type=int, default=4096)
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--local-chunk", type=int, default=128)
    p.add_argument("--fusion", choices=("fixed", "joint"), default="fixed")
    p.add_argument("--retrieval-positions", choices=("original", "rebase"), default="original")
    p.add_argument("--descriptor", choices=("envelope", "representatives"), default="envelope")
    p.add_argument("--routing-query", choices=("mean", "head_max"), default="mean")
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--warmup", type=int, default=32)
    p.add_argument("--anneal", type=int, default=64)
    p.add_argument("--save-every", type=int, default=32)
    p.add_argument("--train-tokens", type=int, default=128)
    p.add_argument("--adapter-lr", type=float, default=2e-3)
    p.add_argument("--projection-lr", type=float, default=2e-5)
    p.add_argument("--answer-weight", type=float, default=1)
    p.add_argument("--train-gate-explore", type=float, default=0.0)
    p.add_argument("--train-gate-calibrate-every", type=int, default=0)
    p.add_argument("--gate-calibration", choices=("swa", "rollout"), default="swa")
    p.add_argument("--train-near-controls", action="store_true")
    p.add_argument("--teacher-block-warmup", action="store_true")
    p.add_argument("--frozen-reader-checkpoint", type=Path)
    p.add_argument("--gate-utility-teacher", action="store_true")
    p.add_argument("--continue-training-from", type=Path)
    p.add_argument("--calibration-cases", type=int, default=12, help="Per token task")
    p.add_argument("--test-cases", type=int, default=48, help="Per token task")
    p.add_argument("--ppl-stride", type=int, default=1)
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--device-kv", action="store_true", help="Keep the cold bank on device")
    return p


def main():
    args = parser().parse_args()
    if (args.steps < args.warmup + args.anneal or min(
        args.anneal, args.train_tokens, args.calibration_cases, args.test_cases,
        args.save_every, args.ppl_stride,
    ) < 1 or args.warmup < 0):
        raise ValueError("Invalid training schedule, sampling stride, or case count")
    if not 0 <= args.train_gate_explore < 1 or args.train_gate_calibrate_every < 0:
        raise ValueError("Invalid training gate exploration or calibration interval")
    if args.frozen_reader_checkpoint and (
        set(args.arms) - GATED_ARMS or args.teacher_block_warmup
    ):
        raise ValueError("A frozen unconditional reader requires gated arms and learned routing")
    if args.gate_utility_teacher and not args.frozen_reader_checkpoint:
        raise ValueError("The utility teacher requires a frozen unconditional reader")
    if args.continue_training_from and (len(args.arms) != 1 or args.arms[0] == "pure"):
        raise ValueError("A continuation checkpoint requires one trainable arm")
    evaluation_paths = args.development_eval or args.test
    train_files, calibration_files, evaluation_files = (
        {path.resolve() for path in paths} for paths in (args.train, args.dev, evaluation_paths)
    )
    if train_files & calibration_files or train_files & evaluation_files or calibration_files & evaluation_files:
        raise ValueError("Training, calibration and evaluation files must be disjoint")
    args.output.mkdir(parents=True, exist_ok=True)
    revision = args.revision or (REVISION if args.model == MODEL else None)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    task = Passkeys(tokenizer, args.window, args.block)
    train_set = Corpus(args.train, args.length)
    calibration = eval_cases(
        Corpus(args.dev, args.length), task, "calibration", args.calibration_cases, 12_033
    )
    split = "development_eval" if args.development_eval else "test"
    evaluation = eval_cases(
        Corpus(evaluation_paths, args.length), task, split, args.test_cases, 31_933
    )
    print(json.dumps({
        "length": args.length, "device": args.device, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "job": os.environ.get("SLURM_JOB_ID"),
    }), flush=True)
    identity = json.loads(json.dumps(vars(args), default=str))
    if args.gate_calibration == "swa":
        identity.pop("gate_calibration")
    if args.continue_training_from:
        identity["continuation_sha256"] = checkpoint_sha256(args.continue_training_from)
    else:
        identity.pop("continue_training_from")
    donor = None
    if args.frozen_reader_checkpoint:
        identity["frozen_reader_sha256"] = checkpoint_sha256(args.frozen_reader_checkpoint)
        donor = torch.load(args.frozen_reader_checkpoint, map_location="cpu")
    summaries = {}
    for arm in args.arms:
        budget, post_rope = ARMS.get(arm, ARMS["pre20"])
        layout = Layout(
            args.window, args.block, args.top_k, args.local_chunk, post_rope,
            args.fusion, args.retrieval_positions, args.descriptor, args.routing_query,
        )
        output = args.output / arm
        output.mkdir(exist_ok=True)
        print(f"Starting {arm}", flush=True)
        model = AdaptedQwen.load(args.model, layout, budget, args.device, revision)
        if donor is not None:
            load_frozen_reader(model, donor, identity)
        if arm != "pure":
            train(args, model, train_set, task, arm, output, {**identity, "arm": arm})
        model.eval()
        threshold = None if arm == "pure" or arm in ALWAYS_ARMS else calibrate(model, calibration, args, budget)
        if threshold is not None:
            write_json(output / "thresholds.json", threshold.cpu().tolist())
        summaries[arm] = evaluate(model, evaluation, args, arm, threshold, output)
        del model
    decisions = {}
    if "pure" in summaries and "always" in summaries:
        for arm in ("pre20", "pre10", "post20"):
            if arm in summaries:
                decisions[arm] = assessment(
                    summaries["pure"]["pure"], summaries["always"]["always"],
                    summaries[arm]["gated"], summaries[arm]["random"],
                )
    write_json(args.output / "summary.json", {
        "settings": identity, "split": split, "metrics": summaries, "point_estimate_criteria": decisions,
    })


if __name__ == "__main__":
    main()
