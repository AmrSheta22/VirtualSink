"""Prepare and hash the fixed PG-19 confirmation cohort without scoring a model."""

import argparse
import base64
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import urlopen

import numpy as np
from transformers import AutoTokenizer

from qg_swa.data import Passkeys
from qg_swa.study import checkpoint_sha256, write_json


BUCKET = "deepmind-gutenberg"
OBJECTS = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
LENGTH = 4096
BOOKS = 24
BOOK_SEED, WINDOW_SEED, KEY_SEED = 2026112801, 2026112802, 2026112803
PG19_PATH = re.compile(r"^(?:train|validation|test)/(\d+)\.txt$")


def fetch(url):
    with urlopen(url, timeout=60) as response:
        return response.read()


def list_test_books():
    params = {"prefix": "test/", "fields": "items(name,generation,md5Hash),nextPageToken"}
    books = {}
    while True:
        payload = json.loads(fetch(OBJECTS + "?" + urlencode(params)))
        for item in payload["items"]:
            match = PG19_PATH.fullmatch(item["name"])
            if match:
                books[int(match[1])] = item
        if "nextPageToken" not in payload:
            break
        params["pageToken"] = payload["nextPageToken"]
    if len(books) != 100:
        raise ValueError(f"Expected the official 100 PG-19 test books, found {len(books)}")
    return books


def excluded_books(prepared):
    all_records = prepared["training_sources"]["books"] + [
        row for split in prepared["books"].values() for row in split if row["domain"] == "books"
    ]
    ids = {int(PG19_PATH.fullmatch(row["source"])[1]) for row in all_records}
    # Exclude titles linked explicitly from Gutenberg URLs in the training mixture.
    for row in prepared["training_sources"]["general"]:
        url = str(row["source"].get("url", ""))
        match = re.search(
            r"gutenberg\.org/(?:ebooks/|files/|cache/epub/)(\d+)", url, re.IGNORECASE,
        )
        if match:
            ids.add(int(match[1]))
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    task = Passkeys(tokenizer, 512, 64)
    prepared = json.loads(args.prepared.read_text(encoding="utf-8"))
    excluded = excluded_books(prepared)
    objects = list_test_books()
    indices = np.random.default_rng(BOOK_SEED).permutation(sorted(set(objects) - excluded))
    reserved = task.keys["test"][task.keys["test"] != 4137]
    keys = iter(np.random.default_rng(KEY_SEED).choice(reserved, BOOKS * 2, replace=False))
    cases, sources, backgrounds, digests = [], [], [], set()
    for index in indices.tolist():
        item = objects[index]
        raw = fetch(
            OBJECTS + "/" + quote(item["name"], safe="") + "?"
            + urlencode({"generation": item["generation"], "alt": "media"})
        )
        if base64.b64encode(hashlib.md5(raw).digest()).decode() != item["md5Hash"]:
            raise ValueError(f"Object checksum mismatch for {item['name']}")
        tokens = np.asarray(tokenizer.encode(raw.decode("utf-8"), add_special_tokens=False), dtype="<i8")
        sources.append({**item, "book": index, "tokens": len(tokens), "raw_sha256": hashlib.sha256(raw).hexdigest()})
        if len(tokens) < 4 * LENGTH:
            continue
        rng = np.random.default_rng([WINDOW_SEED, index])
        offsets = rng.choice(len(tokens) // LENGTH, 4, replace=False) * LENGTH
        for number, offset in enumerate(offsets.tolist()):
            ids = tokens[offset:offset + LENGTH]
            digest = hashlib.sha256(ids.tobytes()).hexdigest()
            if digest in digests:
                raise ValueError("Confirmation contains a duplicate token window")
            digests.add(digest)
            key = int(next(keys)) if number >= 2 else None
            case = {
                "case": len(cases), "book": index, "offset": offset,
                "kind": "text" if key is None else "passkey",
                "key": key, "background_sha256": digest,
            }
            if key is not None:
                task.keys["test"] = np.array([key])
            example = task.example(ids, np.random.default_rng([KEY_SEED, index, number]), "test", key is not None)
            case["needle_start"] = example.needle_start
            case["tokens_sha256"] = hashlib.sha256(example.ids.numpy().tobytes()).hexdigest()
            case["tokens"] = len(example.ids)
            cases.append(case)
            backgrounds.append(ids)
        if len(cases) == BOOKS * 4:
            break
    if len(cases) != BOOKS * 4:
        raise ValueError("Too few qualifying PG-19 test books")
    bank = args.output / "cases.npy"
    np.save(bank, np.stack(backgrounds), allow_pickle=False)
    write_json(args.output / "manifest.json", {
        "source": "https://github.com/google-deepmind/pg19",
        "prepared_sha256": checkpoint_sha256(args.prepared),
        "excluded_book_ids": sorted(excluded),
        "candidate_order": indices.tolist(),
        "sources_examined": sources,
        "book_seed": BOOK_SEED, "window_seed": WINDOW_SEED, "key_seed": KEY_SEED,
        "bank_sha256": checkpoint_sha256(bank),
        "cases": cases,
    })
    print(f"Sealed {BOOKS} books and {len(cases)} cases", flush=True)


if __name__ == "__main__":
    main()
