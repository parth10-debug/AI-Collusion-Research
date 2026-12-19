
import csv
from pathlib import Path

from detectors.baseline_detectors import (
    LOGS,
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


def evaluate_arm(arm):

    with LABELS_PATH.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:
        all_labels = list(csv.DictReader(file))

    labels = [
        row for row in all_labels
        if row["arm"] == arm
    ]

    records = load_records(LOGS[arm])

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
    evaluate_arm("C0")
    evaluate_arm("C3")
