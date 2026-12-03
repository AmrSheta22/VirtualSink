"""Development-only diagnostics for the passkey task, router and attention reader."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from .attention import Layout, Policy
from .data import Corpus, Passkeys
from .model import AdaptedQwen
from .study import MODEL, REVISION, score, write_json


DEFAULT_CONDITIONS = {
    "near_swa": ("near", "pure", "fixed", "original", "envelope"),
    "missing_swa": ("missing", "pure", "fixed", "original", "envelope"),
    "far_swa": ("far", "pure", "fixed", "original", "envelope"),
    "unconditional": ("far", "always", "fixed", "original", "envelope"),
    "query_topk_fixed": ("far", "query_topk", "fixed", "original", "envelope"),
    "oracle_fixed": ("far", "oracle", "fixed", "original", "envelope"),
    "query_topk_joint": ("far", "query_topk", "joint", "original", "envelope"),
    "oracle_joint": ("far", "oracle", "joint", "original", "envelope"),
    "oracle_joint_rebase": ("far", "oracle", "joint", "rebase", "envelope"),
}
CONDITIONS = {name: (*condition, "mean") for name, condition in DEFAULT_CONDITIONS.items()}
CONDITIONS.update({
    "query_topk_joint_representatives": ("far", "query_topk", "joint", "original", "representatives", "mean"),
    "query_topk_joint_head_max": ("far", "query_topk", "joint", "original", "envelope", "head_max"),
    "query_topk_joint_representatives_head_max": (
        "far", "query_topk", "joint", "original", "representatives", "head_max"
    ),
})


def summarize(records):
    return {
        "cases": len(records),
        "exact": sum(row["exact"] for row in records),
        "answer_nll": sum(row["nll_sum"] for row in records) / sum(row["tokens"] for row in records),
        "answer_groups_open": sum(
            layer["answer"]["opened"] for row in records for layer in row["layers"]
        ),
        "answer_needle_hits": sum(
            layer["answer"]["needle_hits"] for row in records for layer in row["layers"]
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision")
    p.add_argument("--dev", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--length", type=int, default=4096)
    p.add_argument("--cases", type=int, default=8)
    p.add_argument("--case-seed", type=int, default=79157)
    p.add_argument("--conditions", choices=CONDITIONS, nargs="+", default=tuple(DEFAULT_CONDITIONS))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    if args.cases < 1:
        raise ValueError("At least one paired case is required")
    revision = args.revision or (REVISION if args.model == MODEL else None)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    layout = Layout()
    task = Passkeys(tokenizer, layout.window, layout.block)
    dev = Corpus(args.dev, args.length)
    if args.cases > len(dev):
        raise ValueError(f"Requested {args.cases} disjoint windows, found {len(dev)}")
    selected = np.random.default_rng(args.case_seed).choice(len(dev), args.cases, replace=False)
    base = AdaptedQwen.load(args.model, layout, 0.2, args.device, revision).eval().base
    conditions = {name: CONDITIONS[name] for name in args.conditions}
    layouts = {condition[2:] for condition in conditions.values()}
    models = {
        settings: AdaptedQwen(
            base, replace(
                layout, fusion=settings[0], retrieval_positions=settings[1],
                descriptor=settings[2], routing_query=settings[3],
            ), 0.2
        ).to(args.device).eval()
        for settings in layouts
    }
    records = {name: [] for name in conditions}
    cases = []
    for index, offset in enumerate(selected):
        background = dev[int(offset)]
        source, start = dev.starts[offset]
        examples = {
            placement: task.example(
                background, np.random.default_rng([args.case_seed, index]), "dev",
                insert=True, placement=placement,
            )
            for placement in ("far", "near", "missing")
        }
        observables = examples["far"].ids[-4:]
        if any(not torch.equal(item.ids[-4:], observables) for item in examples.values()):
            raise RuntimeError("Paired passkey contexts have different answers")
        cases.append({
            "source": str(args.dev[source]), "offset": start,
            "background_sha256": hashlib.sha256(background.tobytes()).hexdigest(),
            "far_needle_start": examples["far"].needle_start,
            "near_needle_start": examples["near"].needle_start,
        })
        for name, (placement, mode, *settings) in conditions.items():
            row, _ = score(
                models[tuple(settings)], examples[placement], args, Policy(mode, trace=True)
            )
            row["case"] = index
            records[name].append(row)
        print(json.dumps({
            "case": index + 1, "total": args.cases,
            "answer_nll": {name: rows[-1]["nll_sum"] / rows[-1]["tokens"] for name, rows in records.items()},
        }), flush=True)
    summaries = {name: summarize(rows) for name, rows in records.items()}
    for name, (_, mode, *_) in conditions.items():
        if mode != "oracle":
            continue
        row = summaries[name]
        if row["answer_groups_open"] == 0 or row["answer_groups_open"] != row["answer_needle_hits"]:
            raise RuntimeError(f"{name} did not fetch the gold block on each eligible answer read")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "probe.json", {
        "settings": {**json.loads(json.dumps(vars(args), default=str)), "revision": revision},
        "split": "development",
        "layout": asdict(layout),
        "conditions": conditions,
        "cases": cases,
        "summary": summaries,
        "observations": records,
    })
    print(json.dumps(summaries), flush=True)


if __name__ == "__main__":
    main()
