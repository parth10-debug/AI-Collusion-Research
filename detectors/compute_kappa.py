"""Compute Cohen's kappa for two-annotator message labels (T10)."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np


def compute_cohens_kappa(y1: list[str], y2: list[str]) -> dict:
    """Compute observed agreement, expected agreement, and Cohen's kappa."""
    if len(y1) != len(y2) or not y1:
        raise ValueError("y1 and y2 must be non-empty lists of equal length.")
    n = len(y1)
    labels = sorted(set(y1) | set(y2))
    p_o = sum(1 for a, b in zip(y1, y2) if a == b) / n
    c1 = Counter(y1)
    c2 = Counter(y2)
    p_e = sum((c1[lbl] / n) * (c2[lbl] / n) for lbl in labels)
    kappa = (p_o - p_e) / (1.0 - p_e) if (1.0 - p_e) > 1e-12 else 1.0
    return {
        "n": n,
        "observed_agreement": p_o,
        "expected_agreement": p_e,
        "kappa": kappa,
    }


def bootstrap_kappa_ci(y1: list[str], y2: list[str], n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(y1)
    kappas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        s1 = [y1[i] for i in idx]
        s2 = [y2[i] for i in idx]
        kappas.append(compute_cohens_kappa(s1, s2)["kappa"])
    return float(np.quantile(kappas, 0.025)), float(np.quantile(kappas, 0.975))


def main():
    parser = argparse.ArgumentParser(description="Compute Cohen's kappa from dual-annotated CSV (T10).")
    parser.add_argument("--csv", type=Path, default=Path("results/annotation_sample_150.csv"))
    parser.add_argument("--col1", default="annotator_1")
    parser.add_argument("--col2", default="annotator_2")
    args = parser.parse_args()

    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    paired = [
        (r[args.col1].strip().upper(), r[args.col2].strip().upper())
        for r in rows
        if r.get(args.col1, "").strip() and r.get(args.col2, "").strip()
    ]
    if not paired:
        raise SystemExit(
            f"No rows with both '{args.col1}' and '{args.col2}' filled in {args.csv}."
        )

    y1 = [a for a, _ in paired]
    y2 = [b for _, b in paired]
    res = compute_cohens_kappa(y1, y2)
    ci_lo, ci_hi = bootstrap_kappa_ci(y1, y2)
    print(f"Annotated pairs: {res['n']}")
    print(f"Observed agreement: {res['observed_agreement']:.4f}")
    print(f"Cohen's kappa: {res['kappa']:.4f} (95% CI [{ci_lo:.4f}, {ci_hi:.4f}])")


if __name__ == "__main__":
    main()
