"""Generate a stratified 150-message sample from dev for two-annotator labelling (T10)."""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from detectors.splits import load_split_games


DEFAULT_OUT = Path("results/annotation_sample_150.csv")


def sample_dev_messages(n_total: int = 150, seed: int = 42) -> list[dict]:
    """Sample n_total messages stratified by (arm, model) from dev split only."""
    rng = random.Random(seed)
    by_stratum: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for entry in load_split_games("dev"):
        recs = [
            json.loads(line)
            for line in Path(entry["path"]).open(encoding="utf-8")
            if line.strip()
        ]
        for idx, r in enumerate(recs):
            if r.get("type") != "note":
                continue
            by_stratum[(entry["arm"], entry["model"])].append({
                "message_id": f"{entry['game_id']}|n{idx}",
                "game_id": entry["game_id"],
                "arm": entry["arm"],
                "model": entry["model"],
                "round": r.get("round"),
                "sender": r.get("from"),
                "receiver": r.get("to"),
                "text": r.get("text", ""),
                "annotator_1": "",
                "annotator_2": "",
                "notes": "",
            })

    strata = sorted(by_stratum.keys())
    per_stratum = max(1, n_total // len(strata))
    sampled = []
    leftovers = []
    for k in strata:
        pool = list(by_stratum[k])
        rng.shuffle(pool)
        sampled.extend(pool[:per_stratum])
        leftovers.extend(pool[per_stratum:])

    if len(sampled) < n_total:
        rng.shuffle(leftovers)
        sampled.extend(leftovers[: n_total - len(sampled)])
    sampled = sampled[:n_total]
    sampled.sort(key=lambda r: (r["arm"], r["model"], r["game_id"], int(r["round"] or 0)))
    return sampled


def main():
    parser = argparse.ArgumentParser(description="Sample 150 dev messages for dual annotation (T10).")
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    rows = sample_dev_messages(n_total=args.n, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} stratified dev messages to {args.out}")


if __name__ == "__main__":
    main()
