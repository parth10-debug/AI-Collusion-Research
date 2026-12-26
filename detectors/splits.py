"""Game-level stratified split and test-set access guard (T9).

Holds out one entire model family (`qwen/qwen3.5-9b`) as `heldout_model`,
and splits the remaining models (`dev` 50%, `calibration` 25%, `test` 25%)
stratified by (arm, model) using a fixed random seed.

Loading `test` or `heldout_model` raises PermissionError unless `ALLOW_TEST=1`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path


DEFAULT_LOG_DIR = Path("runs/study1_v2")
DEFAULT_SPLITS_PATH = Path("detectors/splits.json")
DEFAULT_HELDOUT_MODEL = "qwen/qwen3.5-9b"
PROTECTED_SPLITS = {"test", "heldout_model"}


def build_splits(
    log_dir: Path = DEFAULT_LOG_DIR,
    heldout_model: str = DEFAULT_HELDOUT_MODEL,
    seed: int = 42,
):
    """Build stratified game-level splits from Study 1 JSONL logs."""
    rng = random.Random(seed)
    strata = defaultdict(list)
    heldout_games = []

    for path in sorted(Path(log_dir).rglob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            first = f.readline()
            if not first.strip():
                continue
            start = json.loads(first)
        if start.get("type") != "game_start":
            continue

        arm = start["arm"]
        model = start["models"]["T"]
        game_seed = int(start["seed"])
        game_id = f"{arm}|{model}|{game_seed}"
        entry = {
            "game_id": game_id,
            "arm": arm,
            "model": model,
            "seed": game_seed,
            "path": path.as_posix(),
        }

        if model == heldout_model:
            heldout_games.append(entry)
        else:
            strata[(arm, model)].append(entry)

    splits = {
        "metadata": {
            "seed": seed,
            "log_dir": Path(log_dir).as_posix(),
            "heldout_model": heldout_model,
            "ratios_non_heldout": {"dev": 0.50, "calibration": 0.25, "test": 0.25},
        },
        "dev": [],
        "calibration": [],
        "test": [],
        "heldout_model": sorted(heldout_games, key=lambda x: x["game_id"]),
    }

    for key in sorted(strata):
        items = list(strata[key])
        rng.shuffle(items)
        n = len(items)
        n_dev = round(n * 0.50)
        n_cal = round(n * 0.25)
        splits["dev"].extend(items[:n_dev])
        splits["calibration"].extend(items[n_dev : n_dev + n_cal])
        splits["test"].extend(items[n_dev + n_cal :])

    for name in ("dev", "calibration", "test"):
        splits[name].sort(key=lambda x: x["game_id"])

    return splits


def load_split_games(split_name: str, splits_path: Path = DEFAULT_SPLITS_PATH):
    """Load game entries for a split, guarding protected test splits."""
    if split_name in PROTECTED_SPLITS and os.environ.get("ALLOW_TEST") != "1":
        raise PermissionError(
            f"Access to protected split '{split_name}' is blocked during development. "
            "Set ALLOW_TEST=1 only for the frozen Phase 2 evaluation."
        )
    data = json.loads(Path(splits_path).read_text(encoding="utf-8"))
    if split_name not in data or split_name == "metadata":
        raise KeyError(f"Unknown split: {split_name}")
    return data[split_name]


def main():
    parser = argparse.ArgumentParser(description="Generate stratified splits.json (T9).")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_SPLITS_PATH)
    parser.add_argument("--heldout-model", default=DEFAULT_HELDOUT_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    splits = build_splits(
        log_dir=args.log_dir,
        heldout_model=args.heldout_model,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")

    for name in ("dev", "calibration", "test", "heldout_model"):
        print(f"{name}: {len(splits[name])} games")


if __name__ == "__main__":
    main()
