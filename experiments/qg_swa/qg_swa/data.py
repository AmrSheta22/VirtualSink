from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch


LOCAL_CONTEXT = -2
UNKNOWN_CONTEXT = -1


@dataclass
class Example:
    ids: torch.Tensor
    answer: torch.Tensor
    targets: torch.Tensor
    needle_start: int = -1
    source: Optional[dict] = None


def tokens(path):
    path = Path(path)
    if path.suffix == ".npy":
        data = np.load(path, mmap_mode="r", allow_pickle=False)
    elif path.suffix == ".bin":
        data = np.memmap(path, mode="r", dtype="<i8")
    else:
        raise ValueError(f"Expected .npy or little-endian int64 .bin, got {path}")
    if data.ndim != 1 or not np.issubdtype(data.dtype, np.integer):
        raise ValueError(f"Expected a one-dimensional integer token stream in {path}")
    return data


class Corpus:
    def __init__(self, paths, length):
        self.length = length
        self.paths = tuple(Path(path).resolve() for path in paths)
        self.arrays = [tokens(path) for path in self.paths]
        self.starts = [
            (index, offset)
            for index, array in enumerate(self.arrays)
            for offset in range(0, len(array) - length + 1, length)
        ]
        if not self.starts:
            raise ValueError(f"Each split needs at least one complete {length}-token case")

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        array, start = self.starts[index]
        return np.array(self.arrays[array][start:start + self.length], dtype=np.int64)

    def location(self, index):
        source, offset = self.starts[index]
        return {"file": str(self.paths[source]), "token_offset": offset}


class Passkeys:
    def __init__(self, tokenizer, window, block):
        self.window, self.block = window, block
        self.intro = self.encode(tokenizer, "\nThe archival access code is ")
        self.outro = self.encode(tokenizer, ".\n")
        self.prompt = self.encode(tokenizer, "\nWhat is the archival access code?\nThe code is ")
        self.digits = [self.encode(tokenizer, str(digit)) for digit in range(10)]
        if any(len(digit) != 1 for digit in self.digits):
            raise ValueError("The passkey task expects individually tokenized digits")
        if len(self.intro) + 4 + len(self.outro) > self.block:
            raise ValueError("A complete needle must fit inside a single block")
        order = np.random.default_rng(621311).permutation(10_000)
        self.keys = {
            "train": order[:8000],
            "dev": order[8000:9000],
            "calibration": order[8000:8500],
            "development_eval": order[8500:9000],
            "test": order[9000:],
        }

    @staticmethod
    def encode(tokenizer, value):
        return tokenizer.encode(value, add_special_tokens=False)

    def example(self, sequence, rng, split, insert, placement="far"):
        if placement not in {"far", "near", "missing"}:
            raise ValueError(f"Unknown needle placement {placement}")
        ids = sequence.copy()
        answer = np.zeros(len(ids) - 1, dtype=np.bool_)
        targets = np.full(len(ids), UNKNOWN_CONTEXT, dtype=np.int64)
        offset = -1
        if insert:
            key = int(rng.choice(self.keys[split]))
            digits = [self.digits[int(digit)][0] for digit in f"{key:04d}"]
            pattern = self.intro + digits + self.outro
            question = len(ids) - len(self.prompt) - len(digits)
            blocks = (question - self.window) // self.block
            if blocks < 1:
                raise ValueError("Context is too short for the requested passkey window and block size")
            needle = int(rng.integers(blocks))
            offset = needle * self.block + int(rng.integers(self.block - len(pattern) + 1))
            ids[question:] = self.prompt + digits
            answer[-len(digits):] = True
            if placement == "far":
                targets[question:-1] = needle
            elif placement == "near":
                distance = min(self.window - len(self.prompt) - len(digits), 32)
                if distance < len(pattern):
                    raise ValueError("The complete near needle and prompt must fit in the window")
                offset = question - distance
                targets[question:-1] = LOCAL_CONTEXT
            else:
                offset = -1
            if offset >= 0:
                ids[offset:offset + len(pattern)] = pattern
        return Example(
            torch.from_numpy(ids), torch.from_numpy(answer), torch.from_numpy(targets), offset
        )
