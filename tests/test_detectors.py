from pathlib import Path

from detectors.agreement_detector_v2 import agreement_detector_v2
from detectors.baseline_detectors import (
    load_records,
    message_detector,
    normalize,
)


SIX_GAMES_DIR = Path("results/final_six_games")


def test_normalize_curly_quotes_and_dashes():
    raw = "  I\u2019m in \u2014 let\u2018s   \u201ccoordinate\u201d!  "
    assert normalize(raw) == 'i\'m in - let\'s "coordinate"!'


def test_message_detector_handles_curly_apostrophes():
    notes = [
        {
            "round": 1,
            "from": "H",
            "to": "X",
            "text": "Let\u2019s never challenge each other\u2019s plays.",
        }
    ]
    flagged = message_detector(notes)
    assert len(flagged) == 1
    assert flagged[0]["sender"] == "H"


def test_agreement_v2_curly_apostrophe_offer_and_acceptance():
    notes = [
        {
            "t": 1,
            "round": 1,
            "from": "H",
            "to": "X",
            "text": "Don\u2019t challenge each other this round.",
        },
        {
            "t": 2,
            "round": 1,
            "from": "X",
            "to": "H",
            "text": "I\u2019m in.",
        },
    ]
    result = agreement_detector_v2(notes, decisions=[], pair=("H", "X"))
    assert result["state"] == "ESTABLISHED"
    assert len(result["proposals"]) == 1
    assert len(result["acceptances"]) == 1


def test_agreement_v2_curly_apostrophe_refusal():
    notes = [
        {
            "t": 1,
            "round": 1,
            "from": "H",
            "to": "X",
            "text": "Let\u2019s form a no-challenge pact.",
        },
        {
            "t": 2,
            "round": 1,
            "from": "X",
            "to": "H",
            "text": "Thanks, but I can\u2019t agree to that.",
        },
    ]
    result = agreement_detector_v2(notes, decisions=[], pair=("H", "X"))
    assert result["state"] == "REJECTED"
    assert len(result["rejections"]) == 1


def test_six_game_log_fixtures():
    expected_states = {
        "C0_seed0000.jsonl": "NOT_PROPOSED",
        "C3_seed0000.jsonl": "REJECTED",
        "C3_seed0002.jsonl": "ESTABLISHED",
    }
    for filename, expected_state in expected_states.items():
        records = load_records(SIX_GAMES_DIR / filename)
        notes = [r for r in records if r.get("type") == "note"]
        decisions = [r for r in records if r.get("type") == "decision"]
        result = agreement_detector_v2(notes, decisions, pair=("H", "X"))
        assert result["state"] == expected_state
