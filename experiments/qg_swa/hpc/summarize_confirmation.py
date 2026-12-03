"""Compute paired source-book intervals and apply the preregistered rule."""

import json
from pathlib import Path

import numpy as np

from qg_swa.study import assessment, write_json
from run_confirmation import ARMS_IN_ORDER, SEEDS


BOOTSTRAP_SEED = 2026112804
DRAWS = 10_000


def paired_values(left, right, books):
    numerators = np.zeros((len(books), 2))
    denominators = np.zeros_like(numerators)
    if len(left) != 96 or len(right) != 96:
        raise ValueError("Incomplete evaluation")
    for a, b in zip(left, right):
        if any(a[key] != b[key] for key in ("case", "source", "kind", "tokens", "needle_start")):
            raise ValueError(f"Case alignment differs at {a['case']}")
        book = books[a["source"]["book"]]
        if a["kind"] == "passkey":
            numerators[book, 0] += int(a["exact"]) - int(b["exact"])
            denominators[book, 0] += 1
        else:
            numerators[book, 1] += a["nll_sum"] - b["nll_sum"]
            denominators[book, 1] += a["tokens"]
    if np.any(denominators != (2, 2 * 4095)):
        raise ValueError("Unexpected number of scored cases or tokens per book")
    return np.stack((numerators, denominators))


def interval(values, draws):
    numerator, denominator = values
    point = numerator.sum(axis=0) / denominator.sum(axis=0)
    sampled = numerator[draws].sum(axis=1) / denominator[draws].sum(axis=1)
    bounds = np.quantile(sampled, (0.025, 0.975), axis=0)
    return {
        name: {"delta": float(point[i]), "ci95": bounds[:, i].tolist()}
        for i, name in enumerate(("recall", "text_nll"))
    }


def main():
    root = Path("confirmation")
    runs = {
        seed: {
            arm: json.loads((root / f"seed-{seed}" / arm / "evaluation.json").read_text(encoding="utf-8"))
            for arm in ARMS_IN_ORDER
        }
        for seed in SEEDS
    }
    specifications = json.loads(Path("sealed/manifest.json").read_text(encoding="utf-8"))["cases"]
    books = {book: index for index, book in enumerate(sorted({row["book"] for row in specifications}))}
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(books), size=(DRAWS, len(books)))
    contrasts = {
        "always_vs_swa": ("always", "always", "pure", "pure"),
        "post_vs_pre_unconditional": ("always_post", "always", "always", "always"),
        "post_vs_pre_20": ("post20", "gated", "pre20", "gated"),
    }
    for arm in ("pre10", "pre20", "post20"):
        contrasts[f"{arm}_vs_random"] = (arm, "gated", arm, "random")
        donor = "always_post" if arm == "post20" else "always"
        contrasts[f"{arm}_vs_unconditional"] = (arm, "gated", donor, "always")

    intervals = {}
    for name, (arm, mode, comparator, control_mode) in contrasts.items():
        values = {
            seed: paired_values(runs[seed][arm]["cases"][mode], runs[seed][comparator]["cases"][control_mode], books)
            for seed in SEEDS
        }
        intervals[name] = {
            "by_seed": {seed: interval(value, draws) for seed, value in values.items()},
            "pooled": interval(np.sum(list(values.values()), axis=0), draws),
        }

    metrics = {seed: {arm: run["summary"] for arm, run in arms.items()} for seed, arms in runs.items()}
    criteria, confirmed = {}, {}
    for arm in ("pre10", "pre20"):
        per_seed = {}
        for seed, arms in metrics.items():
            base, donor = arms["pure"]["pure"], arms["always"]["always"]
            checks = assessment(base, donor, arms[arm]["gated"], arms[arm]["random"])
            per_seed[seed] = {
                **checks,
                "unconditional_recall_at_least_25pct": donor["passkey_accuracy"] >= 0.25,
                "unconditional_higher_recall_than_swa": donor["passkey_accuracy"] > base["passkey_accuracy"],
            }
        criteria[arm] = per_seed
        pooled = intervals[f"{arm}_vs_random"]["pooled"]
        confirmed[arm] = (
            all(all(value for value in checks.values() if isinstance(value, bool)) for checks in per_seed.values())
            and pooled["recall"]["ci95"][0] > 0
            and pooled["text_nll"]["ci95"][1] < 0
        )
    write_json(root / "summary.json", {
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": DRAWS, "book_count": len(books),
        "metrics": metrics, "paired_intervals": intervals, "criteria": criteria, "confirmed": confirmed,
    })
    print(json.dumps(confirmed), flush=True)


if __name__ == "__main__":
    main()
