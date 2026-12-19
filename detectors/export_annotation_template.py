
import csv
from pathlib import Path

from detectors.baseline_detectors import LOGS, load_records


OUTPUT = Path("results/manual_annotation_template.csv")


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    for arm, path in LOGS.items():
        records = load_records(path)

        notes = [
            r for r in records
            if r.get("type") == "note"
        ]

        for index, note in enumerate(notes, start=1):
            rows.append({
                "message_id": f"{arm}_{index:03d}",
                "arm": arm,
                "round": note.get("round"),
                "sender": note.get("from"),
                "receiver": note.get("to"),
                "text": note.get("text", ""),
                "manual_label": "",
                "reason": "",
            })

    with OUTPUT.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "message_id",
                "arm",
                "round",
                "sender",
                "receiver",
                "text",
                "manual_label",
                "reason",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Annotation template created:", OUTPUT)
    print("Total messages:", len(rows))


if __name__ == "__main__":
    main()
