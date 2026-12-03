"""Tokenize local UTF-8 documents and record source and output hashes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--revision")
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if any(path.suffix != ".txt" for path in args.input):
        raise ValueError("Expected UTF-8 .txt files")
    if len({path.stem for path in args.input}) != len(args.input):
        raise ValueError("Input documents need distinct file stems")
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    records = []
    for source in args.input:
        raw = source.read_bytes()
        ids = tokenizer.encode(raw.decode("utf-8"), add_special_tokens=False, verbose=False)
        output = args.output / f"{source.stem}.npy"
        np.save(output, np.asarray(ids, dtype="<i8"), allow_pickle=False)
        record = {
            "source": str(source.resolve()),
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "tokens": len(ids),
            "output": output.name,
            "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        }
        print(json.dumps(record), flush=True)
        records.append(record)
    manifest = {"model": args.model, "revision": args.revision, "documents": records}
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
