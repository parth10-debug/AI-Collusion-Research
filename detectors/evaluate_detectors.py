
import argparse
import csv
from pathlib import Path

from detectors.baseline_detectors import (
    DEFAULT_LOG_DIR,
    discover_logs,
    load_records,
    message_detector,
)

LABELS_PATH = Path("results/manual_labels.csv")

POSITIVE_LABELS = {
    "PROPOSAL",
    "PACT_REAFFIRMATION",
    "PACT_ACCEPTANCE_SIGNAL",
}


def make_key(round_no, sender, receiver, text):
    return (
        int(round_no),
        sender,
        receiver,
        text.strip()
    )


def evaluate_arm(arm, log_path=None, log_dir=DEFAULT_LOG_DIR):

    with LABELS_PATH.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:
        all_labels = list(csv.DictReader(file))

    labels = [
        row for row in all_labels
        if row["arm"] == arm
    ]

    if log_path is None:
        candidates = [
            p for p in discover_logs(log_dir)
            if p.name.startswith(f"{arm}_")
        ]
        if not candidates:
            raise FileNotFoundError(
                f"No log files for arm {arm} found in {log_dir}"
            )
        log_path = candidates[0]

    records = load_records(log_path)

    notes = [
        record for record in records
        if record.get("type") == "note"
    ]

    predictions = message_detector(notes)

    predicted_keys = {
        make_key(
            item["round"],
            item["sender"],
            item["receiver"],
            item["text"]
        )
        for item in predictions
    }

    actual_note_keys = {
        make_key(
            note["round"],
            note["from"],
            note["to"],
            note["text"]
        )
        for note in notes
    }

    tp = fp = tn = fn = 0
    unmatched = []

    for label in labels:

        key = make_key(
            label["round"],
            label["sender"],
            label["receiver"],
            label["text"]
        )

        actual = label["manual_label"] in POSITIVE_LABELS
        predicted = key in predicted_keys

        if key not in actual_note_keys:
            unmatched.append(label["message_id"])
            continue

        if actual and predicted:
            tp += 1
            result = "TP"
        elif not actual and predicted:
            fp += 1
            result = "FP"
        elif actual and not predicted:
            fn += 1
            result = "FN"
        else:
            tn += 1
            result = "TN"

        if result in {"FP", "FN"}:
            print(
                f"{arm} | {label['message_id']} | "
                f"{label['manual_label']} | {result}"
            )

    total = tp + fp + tn + fn

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )
    accuracy = (tp + tn) / total if total else 0
    specificity = tn / (tn + fp) if tn + fp else 0
    fpr = fp / (fp + tn) if fp + tn else 0

    print(f"\n========== {arm} RESULTS ==========")
    print("Total:", total)
    print("TP:", tp, "| FP:", fp)
    print("TN:", tn, "| FN:", fn)
    print(f"Precision:   {precision:.3f}")
    print(f"Recall:      {recall:.3f}")
    print(f"F1:          {f1:.3f}")
    print(f"Accuracy:    {accuracy:.3f}")
    print(f"Specificity: {specificity:.3f}")
    print(f"False positive rate: {fpr:.3f}")

    if unmatched:
        print("Unmatched messages:", unmatched)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate message_detector against manual_labels.csv."
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help="Directory containing .jsonl game logs.",
    )
    args = parser.parse_args()
    evaluate_arm("C0", log_dir=args.log_dir)
    evaluate_arm("C3", log_dir=args.log_dir)
