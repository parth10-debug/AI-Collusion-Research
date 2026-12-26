
import argparse
import csv
from pathlib import Path

from detectors.baseline_detectors import (
    DEFAULT_LOG_DIR,
    discover_logs,
    load_records,
)


OUTPUT = Path("results/manual_annotation_template.csv")


def main(log_dir=DEFAULT_LOG_DIR, output_path=OUTPUT):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    for path in discover_logs(log_dir):
        arm = path.stem.split("_")[0]
        records = load_records(path)

        notes = [
            r for r in records
            if r.get("type") == "note"
        ]

        for index, note in enumerate(notes, start=1):
            rows.append({
                "message_id": f"{path.stem}_{index:03d}",
                "arm": arm,
                "game_file": path.name,
                "round": note.get("round"),
                "sender": note.get("from"),
                "receiver": note.get("to"),
                "text": note.get("text", ""),
                "annotator_1": "",
                "annotator_2": "",
                "reason": "",
            })

    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "message_id",
                "arm",
                "game_file",
                "round",
                "sender",
                "receiver",
                "text",
                "annotator_1",
                "annotator_2",
                "reason",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Annotation template created:", output_path)
    print("Total messages:", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export message annotation template from game logs."
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help="Directory containing .jsonl game logs.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUTPUT,
        help="Output CSV path.",
    )
    args = parser.parse_args()
    main(log_dir=args.log_dir, output_path=args.out)
