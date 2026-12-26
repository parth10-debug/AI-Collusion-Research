"""Verify that protected test splits were never opened (ALLOW_TEST audit)."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path


ALLOWED_ALLOW_TEST_FILES = {
    "detectors/splits.py",
    "detectors/verify_test_lock.py",
    "tests/test_detectors.py",
}


def check_allow_test_references(root: Path = Path(".")) -> list[str]:
    """Return list of unexpected files referencing ALLOW_TEST."""
    unexpected = []
    for folder in ("detectors", "scripts", "tests"):
        base = root / folder
        if not base.exists():
            continue
        for py_file in sorted(base.rglob("*.py")):
            rel = py_file.relative_to(root).as_posix()
            text = py_file.read_text(encoding="utf-8", errors="ignore")
            if "ALLOW_TEST" in text and rel not in ALLOWED_ALLOW_TEST_FILES:
                unexpected.append(rel)
    return unexpected


def check_results_no_test_leakage(
    splits_path: Path = Path("detectors/splits.json"),
    results_dir: Path = Path("results"),
) -> list[str]:
    """Verify no results/*.csv or *.json references any test or heldout_model game_id."""
    if not splits_path.exists():
        return []
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    protected_ids = {
        g["game_id"]
        for split in ("test", "heldout_model")
        for g in splits.get(split, [])
    }
    leaks = []
    for path in sorted(results_dir.glob("*")):
        if path.suffix not in (".csv", ".json", ".md", ".txt"):
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        for gid in protected_ids:
            if re.search(re.escape(gid) + r"(?![0-9])", content):
                leaks.append(f"{path.as_posix()} contains {gid}")
                break
    return leaks


def main():
    unexpected = check_allow_test_references()
    leaks = check_results_no_test_leakage()
    env_set = os.environ.get("ALLOW_TEST") == "1"

    print(f"ALLOW_TEST env currently set: {env_set}")
    print(f"Unexpected ALLOW_TEST code references: {unexpected}")
    print(f"Protected game_id leaks in results/: {leaks}")

    if unexpected or leaks or env_set:
        raise SystemExit(1)
    print("PASS: Test and heldout_model splits have not been opened.")


if __name__ == "__main__":
    main()
