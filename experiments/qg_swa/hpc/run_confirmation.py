"""Freeze final artifacts, then evaluate the preregistered unseen cases."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer

from qg_swa.attention import Layout
from qg_swa.data import Passkeys
from qg_swa.model import AdaptedQwen
from qg_swa.study import ARMS, GATED_ARMS, checkpoint_sha256, evaluate, write_json


SEEDS = (20261128, 20261129)
ARMS_IN_ORDER = ("pure", "always", "always_post", "pre10", "pre20", "post20")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paths(seed, arm):
    return Path("runs") / f"seed-{seed}" / arm


def checkpoint_identity(checkpoint, seed, arm, model_path):
    settings = checkpoint["identity"]
    expected = {
        "arm": arm, "arms": [arm], "seed": seed, "steps": 512, "model": model_path,
        "length": 4096, "window": 512, "block": 64, "top_k": 2, "local_chunk": 128,
        "fusion": "joint", "retrieval_positions": "original", "descriptor": "envelope",
        "routing_query": "mean", "gate_calibration": "rollout", "ppl_stride": 1,
    }
    if any(settings[key] != value for key, value in expected.items()):
        raise ValueError(f"Unexpected checkpoint identity for {seed} {arm}")
    if checkpoint["step"] != 512 or [r["step"] for r in checkpoint["history"]] != list(range(1, 513)):
        raise ValueError(f"Incomplete optimizer history for {seed} {arm}")
    if settings["test"] or not settings["development_eval"]:
        raise ValueError(f"Expected a development-only run for {seed} {arm}")
    return settings


def record(files, path):
    files[str(path)] = checkpoint_sha256(path)


def freeze(model_path):
    lock_path = Path("confirmation-lock.json")
    if lock_path.exists():
        raise FileExistsError(lock_path)
    files = {}
    for path in (
        "frozen.sha256", "confirmation-code/prepare_confirmation.py",
        "confirmation-code/run_confirmation.py", "confirmation-code/summarize_confirmation.py",
        "confirmation-code/run_mohesr_confirmation.sh", "sealed/manifest.json", "sealed/cases.npy",
    ):
        record(files, Path(path))
    for seed in SEEDS:
        for arm in ARMS_IN_ORDER[1:]:
            directory = paths(seed, arm)
            checkpoint = directory / arm / "checkpoint.pt"
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            settings = checkpoint_identity(state, seed, arm, model_path)
            record(files, checkpoint)
            summary = directory / "summary.json"
            if read_json(summary)["split"] != "development_eval":
                raise ValueError(f"Missing completed development run for {seed} {arm}")
            record(files, summary)
            if arm in GATED_ARMS:
                donor = "always_post" if arm == "post20" else "always"
                expected_donor = paths(seed, donor) / donor / "checkpoint.pt"
                if settings["frozen_reader_sha256"] != files[str(expected_donor)]:
                    raise ValueError(f"Unexpected frozen reader for {seed} {arm}")
                parent = torch.load(expected_donor, map_location="cpu", weights_only=True)
                for name, tensor in state["model"].items():
                    if not name.split(".")[-1].startswith("gate_") and not torch.equal(tensor, parent["model"][name]):
                        raise ValueError(f"Frozen reader changed for {seed} {arm} at {name}")
                del parent
                record(files, directory / arm / "thresholds.json")
            del state
    write_json(lock_path, {"model": model_path, "sha256": files})
    print(f"Locked {len(files)} artifacts before confirmation", flush=True)


def verified(path, lock):
    if checkpoint_sha256(path) != lock["sha256"][str(path)]:
        raise ValueError(f"Locked artifact changed: {path}")
    return path


def make_cases(lock, model_path):
    manifest = read_json(verified(Path("sealed/manifest.json"), lock))
    bank = np.load(verified(Path("sealed/cases.npy"), lock), allow_pickle=False)
    specs = manifest["cases"]
    if bank.shape != (96, 4096) or len(specs) != 96 or len({r["book"] for r in specs}) != 24:
        raise ValueError("Confirmation cohort differs from preregistration")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    task = Passkeys(tokenizer, 512, 64)
    keys = [row["key"] for row in specs if row["kind"] == "passkey"]
    if len(keys) != 48 or len(set(keys)) != 48 or 4137 in keys or not set(keys) <= set(task.keys["test"]):
        raise ValueError("Confirmation passkeys differ from preregistration")
    cases = []
    for index, (row, ids) in enumerate(zip(specs, bank)):
        book, key = row["book"], row["key"]
        if row["case"] != index or hashlib.sha256(ids.tobytes()).hexdigest() != row["background_sha256"]:
            raise ValueError(f"Unexpected background for case {index}")
        if key is not None:
            task.keys["test"] = np.array([key])
        rng = np.random.default_rng([manifest["key_seed"], book, index % 4])
        example = task.example(ids, rng, "test", key is not None)
        if (
            example.needle_start != row["needle_start"]
            or hashlib.sha256(example.ids.numpy().tobytes()).hexdigest() != row["tokens_sha256"]
        ):
            raise ValueError(f"Unexpected generated tokens for case {index}")
        example.source = {name: row[name] for name in ("book", "offset", "background_sha256", "tokens_sha256")}
        cases.append(example)
    return cases


def run(model_path, index):
    lock = read_json(Path("confirmation-lock.json"))
    if model_path != lock["model"]:
        raise ValueError("Base checkpoint differs from locked model")
    seed, arm = SEEDS[index % 2], ARMS_IN_ORDER[index // 2]
    budget, post_rope = ARMS.get(arm, ARMS["pre20"])
    layout = Layout(window=512, block=64, top_k=2, local_chunk=128, post_rope=post_rope, fusion="joint")
    torch.manual_seed(seed)
    model = AdaptedQwen.load(model_path, layout, budget, "cuda").eval()
    threshold = None
    if arm != "pure":
        directory = paths(seed, arm) / arm
        path = verified(directory / "checkpoint.pt", lock)
        state = torch.load(path, map_location="cpu", weights_only=True)
        checkpoint_identity(state, seed, arm, model_path)
        if state["model"].keys() != model.experiment_state().keys():
            raise ValueError(f"Incomplete model weight set for {seed} {arm}")
        model.load_state_dict(state["model"], strict=False)
        del state
        if arm in GATED_ARMS:
            threshold = torch.tensor(read_json(verified(directory / "thresholds.json", lock)), device="cuda")
            if threshold.shape != (len(model.readers), model.groups) or not bool(threshold.isfinite().all()):
                raise ValueError(f"Invalid gate thresholds for {seed} {arm}")
    cases = make_cases(lock, model_path)
    output = Path("confirmation") / f"seed-{seed}" / arm
    output.mkdir(parents=True, exist_ok=True)
    evaluate(model, cases, SimpleNamespace(device="cuda", device_kv=False, ppl_stride=1, seed=seed),
             arm, threshold, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("index", type=int, nargs="?", choices=range(12))
    args = parser.parse_args()
    if args.index is None:
        freeze(args.model)
    else:
        run(args.model, args.index)
