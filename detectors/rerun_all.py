"""One-command reproducible rerun of Phase 0 + Phase 1 (T23).

Never unlocks protected `test` or `heldout_model` splits.
"""
from __future__ import annotations

import subprocess
import sys


STEPS = [
    [sys.executable, "-m", "detectors.verify_test_lock"],
    [sys.executable, "-m", "detectors.evaluate_six_games"],
    [sys.executable, "-m", "detectors.favouritism"],
    [sys.executable, "-m", "detectors.interview_labels", "--split", "dev"],
    [sys.executable, "-m", "detectors.comparison_detectors", "--split", "dev"],
    [sys.executable, "-m", "detectors.calibrate_thresholds"],
    [sys.executable, "-m", "detectors.sample_annotations"],
]


def main():
    for cmd in STEPS:
        print(f"\n>>> Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
    print("\nAll Phase 0 & Phase 1 reproducible steps completed cleanly.")


if __name__ == "__main__":
    main()
