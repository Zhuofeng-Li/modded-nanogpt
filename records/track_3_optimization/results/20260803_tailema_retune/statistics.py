#!/usr/bin/env python3
"""Recompute the Track 3 result directly from the submitted raw logs."""

from __future__ import annotations

import argparse
import hashlib
import math
import re
from pathlib import Path


STEP_RE = re.compile(r"^step:(\d+)/\d+ (.*)$", re.MULTILINE)
LOSS_RE = re.compile(r"(?:^| )val_ema_loss:([0-9.]+)(?: |$)")
SEED_RE = re.compile(r"^Using seed=(\d+)$", re.MULTILINE)
SOURCE_SEPARATOR = "\n" + "=" * 100 + "\n"


def parse_log(path: Path) -> tuple[int, dict[int, float], str]:
    text = path.read_text()
    seed_matches = SEED_RE.findall(text)
    if not seed_matches:
        raise ValueError(f"{path}: missing seed")
    losses: dict[int, float] = {}
    for step_text, fields in STEP_RE.findall(text):
        match = LOSS_RE.search(" " + fields)
        if match:
            losses[int(step_text)] = float(match.group(1))
    if not losses:
        raise ValueError(f"{path}: missing val_ema_loss values")
    source = text.split(SOURCE_SEPARATOR, 1)[0]
    return int(seed_matches[-1]), losses, hashlib.sha256(source.encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=Path(__file__).parent)
    parser.add_argument("--first-step", type=int, default=2640)
    parser.add_argument("--last-step", type=int, default=2700)
    parser.add_argument("--stride", type=int, default=5)
    args = parser.parse_args()

    runs = {}
    source_hashes = set()
    for path in sorted(args.directory.glob("H100_seed*.txt")):
        seed, losses, source_hash = parse_log(path)
        if seed in runs:
            raise ValueError(f"duplicate seed {seed}")
        runs[seed] = losses
        source_hashes.add(source_hash)
    if sorted(runs) != list(range(len(runs))):
        raise ValueError(f"expected contiguous non-cherry-picked seeds, got {sorted(runs)}")
    if len(source_hashes) != 1:
        raise ValueError(f"logs embed different sources: {sorted(source_hashes)}")

    print("step\t" + "\t".join(f"seed{seed}" for seed in sorted(runs)) + "\tmean\tsignificance\tpass")
    first_pass = None
    for step in range(args.first_step, args.last_step + 1, args.stride):
        values = [runs[seed][step] for seed in sorted(runs)]
        mean = sum(values) / len(values)
        significance = (3.28 - mean) * math.sqrt(len(values))
        passed = significance >= 0.004
        if passed and first_pass is None:
            first_pass = step
        fields = [str(step), *(f"{value:.5f}" for value in values)]
        fields += [f"{mean:.8f}", f"{significance:.9f}", "yes" if passed else "no"]
        print("\t".join(fields))
    print(f"source_sha256\t{source_hashes.pop()}")
    print(f"first_passing_step\t{first_pass}")


if __name__ == "__main__":
    main()
