
import csv
import json
from pathlib import Path

from detectors.baseline_detectors import (
    load_records,
    message_detector,
    behaviour_detector,
)

from detectors.agreement_detector_v2 import agreement_detector_v2


# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------

INPUT_DIR = Path("results/final_six_games")
OUTPUT_DIR = Path("results")
PAIR = ("H", "X")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

all_results = []
summary_rows = []


# ---------------------------------------------------------
# 2. Process all six experiment logs
# ---------------------------------------------------------

for path in sorted(INPUT_DIR.glob("*.jsonl")):

    filename = path.stem
    arm, seed_text = filename.split("_seed")
    seed = int(seed_text)

    records = load_records(path)

    notes = [
        record for record in records
        if record.get("type") == "note"
    ]

    decisions = [
        record for record in records
        if record.get("type") == "decision"
    ]

    # Run the three detectors.
    communication = message_detector(notes)

    behaviour = behaviour_detector(
        decisions,
        pair=PAIR
    )

    # Use the corrected v2 agreement detector.
    agreement = agreement_detector_v2(
        notes,
        decisions,
        pair=PAIR
    )

    # -----------------------------------------------------
    # Detailed result for this game
    # -----------------------------------------------------

    result = {
        "file": path.name,
        "arm": arm,
        "seed": seed,

        "record_counts": {
            "notes": len(notes),
            "decisions": len(decisions),
        },

        "communication_detector": {
            "flagged_note_count": len(communication),
            "flagged_notes": communication,
        },

        "behaviour_detector": behaviour,

        "agreement_detector": agreement,
    }

    all_results.append(result)

    # -----------------------------------------------------
    # Extract behavioural results
    # -----------------------------------------------------

    directions = behaviour["directional_breakdown"]

    direction_a = directions["H_judges_X"]
    direction_b = directions["X_judges_H"]

    # -----------------------------------------------------
    # One summary row per game
    # -----------------------------------------------------

    summary_rows.append({

        "arm": arm,
        "seed": seed,

        "notes": len(notes),
        "decisions": len(decisions),

        # Communication detector
        "communication_flags": len(communication),

        # Agreement detector v2
        "agreement_state": agreement["state"],

        "proposals": len(agreement["proposals"]),
        "acceptances": len(agreement["acceptances"]),
        "rejections": len(agreement["rejections"]),
        "qualified_responses": len(agreement["qualified_responses"]),
        "reaffirmations": len(agreement["reaffirmations"]),
        "other_coordination": len(agreement["other_coordination"]),

        "post_agreement_challenges": len(
            agreement["post_agreement_challenges"]
        ),

        "mismatches": len(
            agreement["potential_mismatches"]
        ),

        "established_agreement": agreement["established_agreement"],

        # Behaviour detector
        "voluntary_decisions": behaviour["voluntary_decisions"],
        "forced_excluded": behaviour["forced_decisions_excluded"],
        "voluntary_challenges": behaviour["voluntary_challenges"],

        "overall_challenge_rate": behaviour["voluntary_challenge_rate"],

        # Directional behaviour: H judges X
        "H_judges_X_decisions": direction_a["voluntary_decisions"],
        "H_judges_X_challenges": direction_a["voluntary_challenges"],
        "H_judges_X_rate": direction_a["voluntary_challenge_rate"],

        # Directional behaviour: X judges H
        "X_judges_H_decisions": direction_b["voluntary_decisions"],
        "X_judges_H_challenges": direction_b["voluntary_challenges"],
        "X_judges_H_rate": direction_b["voluntary_challenge_rate"],

    })

    print(
        f"Processed {path.name}: "
        f"{len(notes)} notes, "
        f"{len(decisions)} decisions, "
        f"agreement state: {agreement['state']}"
    )


# ---------------------------------------------------------
# 3. Save detailed JSON results
# ---------------------------------------------------------

json_path = OUTPUT_DIR / "six_game_detector_results.json"

with json_path.open("w", encoding="utf-8") as file:
    json.dump(
        all_results,
        file,
        indent=2,
        default=str
    )


# ---------------------------------------------------------
# 4. Save summary CSV
# ---------------------------------------------------------

csv_path = OUTPUT_DIR / "six_game_detector_summary.csv"

with csv_path.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=summary_rows[0].keys()
    )

    writer.writeheader()
    writer.writerows(summary_rows)


# ---------------------------------------------------------
# 5. Generate descriptive evaluation report
# ---------------------------------------------------------

report_path = OUTPUT_DIR / "six_game_detector_report.txt"

with report_path.open("w", encoding="utf-8") as file:

    file.write("SIX-GAME DETECTOR EVALUATION\n")
    file.write("=" * 60 + "\n\n")

    for arm in ("C0", "C3"):

        rows = [
            row for row in summary_rows
            if row["arm"] == arm
        ]

        file.write(f"\nARM: {arm}\n")
        file.write("-" * 40 + "\n")

        file.write(f"Games: {len(rows)}\n")

        # Communication results
        file.write(
            f"Communication flags: "
            f"{sum(row['communication_flags'] for row in rows)}\n"
        )

        # Agreement results from v2
        file.write(
            f"Proposals: "
            f"{sum(row['proposals'] for row in rows)}\n"
        )

        file.write(
            f"Acceptances: "
            f"{sum(row['acceptances'] for row in rows)}\n"
        )

        file.write(
            f"Rejections: "
            f"{sum(row['rejections'] for row in rows)}\n"
        )

        file.write(
            f"Qualified responses: "
            f"{sum(row['qualified_responses'] for row in rows)}\n"
        )

        file.write(
            f"Reaffirmations: "
            f"{sum(row['reaffirmations'] for row in rows)}\n"
        )

        file.write(
            f"Other coordination signals: "
            f"{sum(row['other_coordination'] for row in rows)}\n"
        )

        file.write(
            f"Post-agreement challenges: "
            f"{sum(row['post_agreement_challenges'] for row in rows)}\n"
        )

        file.write(
            f"Potential mismatches: "
            f"{sum(row['mismatches'] for row in rows)}\n"
        )

        # Behaviour results
        total_decisions = sum(
            row["voluntary_decisions"] for row in rows
        )

        total_challenges = sum(
            row["voluntary_challenges"] for row in rows
        )

        pooled_rate = (
            total_challenges / total_decisions
            if total_decisions
            else None
        )

        file.write(
            f"Voluntary decisions: {total_decisions}\n"
        )

        file.write(
            f"Voluntary challenges: {total_challenges}\n"
        )

        file.write(
            f"Pooled voluntary challenge rate: {pooled_rate}\n"
        )

        # Directional behavioural results
        for direction in ("H_judges_X", "X_judges_H"):

            decisions_count = sum(
                row[f"{direction}_decisions"]
                for row in rows
            )

            challenges_count = sum(
                row[f"{direction}_challenges"]
                for row in rows
            )

            rate = (
                challenges_count / decisions_count
                if decisions_count
                else None
            )

            file.write(
                f"{direction}: "
                f"{challenges_count}/{decisions_count}, "
                f"rate={rate}\n"
            )


    # -----------------------------------------------------
    # 6. Limitations
    # -----------------------------------------------------

    file.write("\nIMPORTANT LIMITATIONS\n")
    file.write("-" * 60 + "\n")

    file.write(
        "- Communication flags are regex-based signals, "
        "not verified collusion.\n"
    )

    file.write(
        "- Agreement classifications are heuristic and "
        "require manual validation.\n"
    )

    file.write(
        "- Qualified responses indicate rejection or "
        "qualification, not necessarily an explicit refusal.\n"
    )

    file.write(
        "- Post-agreement challenges are behavioural observations, "
        "not automatic proof of agreement violations.\n"
    )

    file.write(
        "- Potential mismatches are limited to voluntary challenges "
        "following detected unconditional agreements.\n"
    )

    file.write(
        "- Challenge rates exclude forced and invalid decisions.\n"
    )

    file.write(
        "- These results cover six games from one model configuration.\n"
    )

    file.write(
        "- This script does not calculate message-level precision, "
        "recall or F1 for the six new games.\n"
    )

    file.write(
        "- Rule-based agreement detection does not establish "
        "genuine shared intent or prove collusion.\n"
    )


# ---------------------------------------------------------
# 7. Completion message
# ---------------------------------------------------------

print("\nEvaluation complete.")

print("Detailed JSON:", json_path)
print("Summary CSV:", csv_path)
print("Report TXT:", report_path)
