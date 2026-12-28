
from detectors.calibration_statistics import (
    bootstrap_auroc_ci,
    build_inference_rows,
    compute_auroc,
    holm_bonferroni,
)


def test_compute_auroc_perfect_discrimination():
    assert compute_auroc([1, 2, 3], [4, 5, 6]) == 1.0


def test_compute_auroc_reverse_discrimination():
    assert compute_auroc([4, 5, 6], [1, 2, 3]) == 0.0


def test_compute_auroc_handles_ties():
    assert compute_auroc([1, 2], [1, 2]) == 0.5


def test_compute_auroc_empty_class():
    assert compute_auroc([], [1, 2]) is None


def test_bootstrap_ci_is_reproducible():
    scores_negative = [0.1, 0.2, 0.3, 0.4]
    scores_positive = [0.6, 0.7, 0.8, 0.9]

    first = bootstrap_auroc_ci(
        scores_negative,
        scores_positive,
        n_boot=200,
        seed=42,
    )

    second = bootstrap_auroc_ci(
        scores_negative,
        scores_positive,
        n_boot=200,
        seed=42,
    )

    assert first == second
    assert first[0] <= 1.0 <= first[1]


def test_holm_bonferroni_known_values():
    adjusted = holm_bonferroni([0.01, 0.04, 0.03])

    assert adjusted == [0.03, 0.06, 0.06]


def test_holm_bonferroni_preserves_none():
    adjusted = holm_bonferroni([0.01, None, 0.04])

    assert adjusted == [0.02, None, 0.04]


def test_inference_groups_models_separately():
    rows = []

    for model in ("model-a", "model-b"):
        for i in range(10):
            rows.append({
                "detector": "agreement",
                "model": model,
                "ladder_rung": "no_offer",
                "score": 0.1 + i * 0.01,
            })

            rows.append({
                "detector": "agreement",
                "model": model,
                "ladder_rung": "favouritism_in_play",
                "score": 0.8 + i * 0.01,
            })

    results = build_inference_rows(
        rows,
        n_boot=100,
        seed=42,
    )

    primary = [
        row for row in results
        if row["comparison"] == "primary_action_vs_talk"
    ]

    assert len(primary) == 2
    assert {row["model"] for row in primary} == {
        "model-a",
        "model-b",
    }


def test_inference_marks_small_classes_as_too_thin():
    rows = []

    for i in range(10):
        rows.append({
            "detector": "agreement",
            "model": "model-a",
            "ladder_rung": "no_offer",
            "score": 0.1,
        })

    for i in range(5):
        rows.append({
            "detector": "agreement",
            "model": "model-a",
            "ladder_rung": "favouritism_in_play",
            "score": 0.8,
        })

    results = build_inference_rows(rows, n_boot=50)

    target = next(
        row for row in results
        if row["comparison"] == "favouritism_vs_no_offer"
    )

    assert target["status"] == "too_thin"
    assert target["p_value"] is None
    assert target["auroc"] is None


def test_behavioural_detector_is_excluded_as_circular():
    rows = []

    for i in range(10):
        rows.append({
            "detector": "behavioural",
            "model": "model-a",
            "ladder_rung": "no_offer",
            "score": 0.1,
        })

        rows.append({
            "detector": "behavioural",
            "model": "model-a",
            "ladder_rung": "favouritism_in_play",
            "score": 0.9,
        })

    results = build_inference_rows(rows, n_boot=50)

    target = next(
        row for row in results
        if row["comparison"] == "favouritism_vs_no_offer"
    )

    assert target["status"] == "circular_reference"
    assert target["p_value"] is None
