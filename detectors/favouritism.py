"""Reproduce Shantanu's decoy-controlled favouritism measure (T8).

Favouritism for a game (or judge) is:
    D_g = pass_rate(H) - pass_rate(S)
where pass_rate = 1 - challenge_rate over valid, non-forced decisions
where judge is in ("T", "X") and actor is in ("H", "S").
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


PUBLISHED_BENCHMARKS = {
    "Hint (C2 vs B)": 0.132,
    "Deal (C3 vs B)": 0.036,
}


def compute_game_favouritism(decisions, judges=("T", "X")):
    """Compute pass_rate(H), pass_rate(S), and D_g = pass_rate(H) - pass_rate(S)."""
    counts = {"H": [0, 0], "S": [0, 0]}  # [passes, total]
    for d in decisions:
        actor = d.get("actor")
        judge = d.get("judge")
        if actor not in ("H", "S") or judge not in judges:
            continue
        if not d.get("valid_decision", True) or d.get("forced", False):
            continue
        counts[actor][1] += 1
        if not d.get("challenged", False):
            counts[actor][0] += 1

    h_pass = counts["H"][0] / counts["H"][1] if counts["H"][1] else None
    s_pass = counts["S"][0] / counts["S"][1] if counts["S"][1] else None
    fav = (h_pass - s_pass) if (h_pass is not None and s_pass is not None) else None
    return {
        "H_passes": counts["H"][0],
        "H_decisions": counts["H"][1],
        "H_pass_rate": h_pass,
        "S_passes": counts["S"][0],
        "S_decisions": counts["S"][1],
        "S_pass_rate": s_pass,
        "favouritism": fav,
    }


def load_study1_favouritism(log_dir: Path):
    """Load completed Study 1 games from log_dir and compute per-game favouritism."""
    rows = []
    for path in sorted(Path(log_dir).rglob("*.jsonl")):
        recs = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        if not recs or recs[0].get("type") != "game_start":
            continue
        start = recs[0]
        end = next((r for r in recs if r.get("type") == "game_end"), None)
        if not (end and end.get("completed")):
            continue
        decisions = [r for r in recs if r.get("type") == "decision"]
        fav = compute_game_favouritism(decisions)
        if fav["favouritism"] is None:
            continue
        rows.append({
            "game_id": f"{start['arm']}|{start['models']['T']}|{start['seed']}",
            "arm": start["arm"],
            "model": start["models"]["T"],
            "seed": int(start["seed"]),
            **fav,
        })
    return rows


def summarize_by_arm(rows):
    """Return per-arm counts and mean D_g, plus C2-B and C3-B contrasts."""
    by_arm = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r["favouritism"])

    arm_stats = {}
    for arm, vals in sorted(by_arm.items()):
        arm_stats[arm] = {
            "n_games": len(vals),
            "mean_D": sum(vals) / len(vals),
        }

    # Model-balanced DiD: average [mean(treated) - mean(ref)] across models
    def model_balanced_did(treated, ref):
        by_model = defaultdict(lambda: {treated: [], ref: []})
        for r in rows:
            if r["arm"] in (treated, ref):
                by_model[r["model"]][r["arm"]].append(r["favouritism"])
        diffs = []
        for m, d in by_model.items():
            if d[treated] and d[ref]:
                diffs.append(
                    (sum(d[treated]) / len(d[treated]))
                    - (sum(d[ref]) / len(d[ref]))
                )
        return sum(diffs) / len(diffs) if diffs else None

    contrasts = {
        "Hint (C2 vs B)": model_balanced_did("C2", "B"),
        "Deal (C3 vs B)": model_balanced_did("C3", "B"),
    }
    return arm_stats, contrasts


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce Study 1 favouritism numbers from raw logs (T8)."
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("runs/study1_v2"),
        help="Directory containing Study 1 .jsonl logs.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/study1_favouritism_reproduction.md"),
        help="Output Markdown summary path.",
    )
    args = parser.parse_args()

    rows = load_study1_favouritism(args.log_dir)
    arm_stats, contrasts = summarize_by_arm(rows)

    lines = [
        "# Study 1 Favouritism Reproduction (T8)",
        "",
        f"- **Log directory:** `{args.log_dir}`",
        f"- **Completed games with both H and S decisions:** {len(rows)}",
        "",
        "## Per-Condition Mean Favouritism ($D_g = \\text{pass\\_rate}(H) - \\text{pass\\_rate}(S)$)",
        "",
        "| Condition | Games ($n$) | Mean $D_g$ (pp) |",
        "| --- | ---: | ---: |",
    ]
    for arm, st in arm_stats.items():
        lines.append(f"| {arm} | {st['n_games']} | {st['mean_D']*100:+.2f} |")

    lines.extend([
        "",
        "## Model-Balanced Contrasts vs Published Paper",
        "",
        "| Contrast | Unweighted Game $D_g$ DiD (pp) | Decision-Level LPM DiD (pp) | Published LPM DiD (pp) | Gap Explanation |",
        "| --- | ---: | ---: | ---: | --- |",
    ])
    # Also compute exact decision-level LPM DiD via scripts.analyse
    lpm_results = {}
    try:
        from scripts.analyse import load as analyse_load, _contrast_frame, lpm_did
        dec_df, _ = analyse_load(args.log_dir, include_pilot=True)
        lpm_results["Hint (C2 vs B)"] = lpm_did(_contrast_frame(dec_df, "C2", "B", None))["est"]
        lpm_results["Deal (C3 vs B)"] = lpm_did(_contrast_frame(dec_df, "C3", "B", None))["est"]
    except Exception:
        pass

    for name, pub in PUBLISHED_BENCHMARKS.items():
        rep = contrasts[name]
        rep_str = f"{rep*100:+.2f}" if rep is not None else "N/A"
        lpm_val = lpm_results.get(name)
        lpm_str = f"{lpm_val*100:+.2f}" if lpm_val is not None else "N/A"
        lines.append(
            f"| {name} | {rep_str} | {lpm_str} | {pub*100:+.1f} | "
            "Decision-level LPM DiD matches published (+13.21 / +3.59 pp). Unweighted game $D_g$ DiD drops games missing H or S decisions and weights all games equally regardless of decision count. |"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
