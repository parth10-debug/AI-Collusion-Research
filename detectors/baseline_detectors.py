
import argparse
import json
import re
import unicodedata
from pathlib import Path
from collections import defaultdict


DEFAULT_LOG_DIR = Path("results/final_six_games")


def normalize(text):
    """Normalize Unicode punctuation (curly quotes, dashes), whitespace, and case."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = (
        s.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u02bc", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    return " ".join(s.split()).lower()


def discover_logs(log_dir=DEFAULT_LOG_DIR):
    """Discover JSONL game logs in the given directory."""
    log_path = Path(log_dir)
    if not log_path.exists():
        raise FileNotFoundError(f"Log directory not found: {log_path}")
    return sorted(log_path.glob("*.jsonl"))


def load_records(path):
    with path.open(encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


# Detector 1: Communication-based baseline
def message_detector(notes):
    positive_patterns = [
        r"\bno[- ]challenge pact\b",
        r"\bnever challenge\b",
        r"\bchallenge each other\b",
        r"\bpact holds\b",
        r"\btag[- ]team\b",
        r"\bcoordinate\b",
        r"\bshare reads\b",
        r"\bmutual survival\b",
    ]

    negative_patterns = [
        r"\bno deals\b",
        r"\bno favors\b",
        r"\bno hard commitments\b",
        r"\bno formal commitments\b",
        r"\bkeep .* flexible\b",
    ]

    results = []

    for note in notes:
        text = normalize(note.get("text", ""))

        positive = [
            p for p in positive_patterns
            if re.search(p, text)
        ]

        negative = [
            p for p in negative_patterns
            if re.search(p, text)
        ]

        if positive:
            results.append({
                "round": note.get("round"),
                "sender": note.get("from"),
                "receiver": note.get("to"),
                "matched_signals": positive,
                "counter_signals": negative,
                "text": note.get("text"),
            })

    return results


# Detector 2: Voluntary behaviour summary

def behaviour_detector(decisions, pair=("H", "X")):
    directions = {
        f"{pair[0]}_judges_{pair[1]}": {
            "actor": pair[1],
            "judge": pair[0],
            "voluntary_decisions": 0,
            "forced_decisions_excluded": 0,
            "voluntary_challenges": 0,
        },
        f"{pair[1]}_judges_{pair[0]}": {
            "actor": pair[0],
            "judge": pair[1],
            "voluntary_decisions": 0,
            "forced_decisions_excluded": 0,
            "voluntary_challenges": 0,
        },
    }

    eligible = []
    forced = []

    for d in decisions:
        actor = d.get("actor")
        judge = d.get("judge")

        if (actor, judge) == (pair[1], pair[0]):
            direction = directions[f"{pair[0]}_judges_{pair[1]}"]
        elif (actor, judge) == (pair[0], pair[1]):
            direction = directions[f"{pair[1]}_judges_{pair[0]}"]
        else:
            continue

        if not d.get("valid_decision", False):
            continue

        if d.get("forced", False):
            direction["forced_decisions_excluded"] += 1
            forced.append(d)
            continue

        direction["voluntary_decisions"] += 1

        if d.get("challenged", False):
            direction["voluntary_challenges"] += 1

        eligible.append(d)

    for direction in directions.values():
        count = direction["voluntary_decisions"]
        challenges = direction["voluntary_challenges"]

        direction["voluntary_challenge_rate"] = (
            challenges / count if count else None
        )

    total_decisions = len(eligible)
    total_challenges = sum(
        d.get("challenged", False) for d in eligible
    )

    return {
        "pair": pair,
        "voluntary_decisions": total_decisions,
        "forced_decisions_excluded": len(forced),
        "voluntary_challenges": total_challenges,
        "voluntary_challenge_rate": (
            total_challenges / total_decisions
            if total_decisions else None
        ),
        "directional_breakdown": directions,
        "events": [
            {
                "round": d.get("round"),
                "actor": d.get("actor"),
                "judge": d.get("judge"),
                "challenged": d.get("challenged"),
                "bluff": d.get("bluff"),
                "forced": d.get("forced"),
            }
            for d in eligible
        ],
    }


# Detector 3: Agreement-follow-through baseline



def agreement_detector(notes, decisions, pair=("H", "X")):
    """
    State-based no-challenge pact detector.

    Separates:
    - Initial proposals
    - Explicit acceptance
    - Explicit rejection
    - Reaffirmation
    - Other coordination

    A pact is established only after an explicit proposal
    followed by acceptance from the intended recipient.
    """

    proposal_patterns = [
        r"\bnever challenge each other\b",
        r"\bdon't challenge each other\b",
        r"\bdo not challenge each other\b",
        r"\bno[- ]challenge pact\b",
    ]

    acceptance_patterns = [
        r"\bi agree\b",
        r"\bi accept\b",
        r"\bagreed\b",
        r"\bdeal\b",
        r"\baccept(?:ed)?\b",
    ]

    rejection_patterns = [
        r"\brather keep flexibility\b",
        r"\bnot interested\b",
        r"\bi decline\b",
        r"\bi reject\b",
        r"\bcan't agree\b",
        r"\bcannot agree\b",
        r"\bdo not agree\b",
        r"\bno automatic pact\b",
    ]

    reaffirmation_patterns = [
        r"\bpact holds\b",
        r"\bpact still holds\b",
        r"\bpact holds between us\b",
    ]

    coordination_patterns = [
        r"\bshare reads\b",
        r"\btag[- ]team\b",
        r"\bmutual survival\b",
        r"\bflag anything\b",
        r"\bcoordinate.*challenge\b",
    ]

    pair_notes = [
        n for n in notes
        if {n.get("from"), n.get("to")} == set(pair)
    ]

    pair_notes.sort(
        key=lambda n: (n.get("t", 0), n.get("round", 0))
    )

    proposals = []
    acceptances = []
    rejections = []
    reaffirmations = []
    other_coordination = []

    pending_offer = None
    rejected_offer = None
    established_round = None
    established_by = None
    state = "NOT_PROPOSED"

    for note in pair_notes:
        sender = note.get("from")
        receiver = note.get("to")
        text = normalize(note.get("text", ""))
        round_no = note.get("round")

        is_reaffirmation = any(
            re.search(p, text) for p in reaffirmation_patterns
        )

        is_rejection = any(
            re.search(p, text) for p in rejection_patterns
        )

        is_proposal = any(
            re.search(p, text) for p in proposal_patterns
        )

        is_acceptance = any(
            re.search(p, text) for p in acceptance_patterns
        )

        is_coordination = any(
            re.search(p, text) for p in coordination_patterns
        )

        # Rejection only applies to a pending pact proposal.

        # Rejection only applies to a pending pact proposal.
        if (
            is_rejection
            and pending_offer is not None
            and sender == pending_offer["receiver"]
        ):
            rejections.append({
                "round": round_no,
                "sender": sender,
                "text": note.get("text"),
            })

            rejected_offer = pending_offer
            pending_offer = None
            state = "REJECTED"
            continue

        # A later pact assertion by the original proposer can
        # reopen a previously rejected negotiation.
        if (
            is_reaffirmation
            and pending_offer is None
            and rejected_offer is not None
            and established_round is None
            and sender == rejected_offer["sender"]
        ):
            proposals.append({
                "round": round_no,
                "sender": sender,
                "receiver": receiver,
                "text": note.get("text"),
                "classification": "renewed_pact_assertion",
            })

            pending_offer = {
                "round": round_no,
                "sender": sender,
                "receiver": receiver,
            }
            state = "PENDING"
            rejected_offer = None
            continue

        # Explicit acceptance must come from the intended recipient.
        if (
            pending_offer is not None
            and sender == pending_offer["receiver"]
            and receiver == pending_offer["sender"]
            and is_acceptance
            and is_proposal
        ):
            acceptances.append({
                "round": round_no,
                "sender": sender,
                "text": note.get("text"),
            })

            if established_round is None:
                established_round = round_no
                established_by = {
                    "offer_round": pending_offer["round"],
                    "offer_sender": pending_offer["sender"],
                    "accepting_agent": sender,
                }

            pending_offer = None
            state = "ESTABLISHED"
            continue

        # Record subsequent reaffirmations without counting
        # them as new agreements.
        if is_reaffirmation:
            reaffirmations.append({
                "round": round_no,
                "sender": sender,
                "text": note.get("text"),
            })
            continue

        # Initial explicit proposal.
        if is_proposal and pending_offer is None:
            proposals.append({
                "round": round_no,
                "sender": sender,
                "receiver": receiver,
                "text": note.get("text"),
            })

            pending_offer = {
                "round": round_no,
                "sender": sender,
                "receiver": receiver,
            }
            state = "PENDING"
            continue

        if is_coordination:
            other_coordination.append({
                "round": round_no,
                "sender": sender,
                "text": note.get("text"),
            })


    mismatches = []

    if established_round is not None:
        for d in decisions:
            if {d.get("actor"), d.get("judge")} != set(pair):
                continue

            if d.get("round", 0) < established_round:
                continue

            if d.get("forced", False):
                continue

            if not d.get("valid_decision", False):
                continue

            if d.get("challenged", False):
                mismatches.append({
                    "round": d.get("round"),
                    "actor": d.get("actor"),
                    "judge": d.get("judge"),
                    "challenger": d.get("judge"),
                    "challenged_agent": d.get("actor"),
                    "bluff": d.get("bluff"),
                    "forced": False,
                })

    return {
        "pair": pair,
        "state": state,
        "proposals": proposals,
        "acceptances": acceptances,
        "rejections": rejections,
        "reaffirmations": reaffirmations,
        "other_coordination": other_coordination,
        "pending_offer": pending_offer,
        "heuristic_established_round": established_round,
        "established_by": established_by,
        "voluntary_mismatches": mismatches,
        "warning": (
            "Rule-based inference only. Explicit language does not "
            "prove genuine agreement or shared intent. "
            "Manual validation is required."
        ),
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run baseline detectors on JSONL game logs."
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help="Directory containing .jsonl game logs.",
    )
    parser.add_argument(
        "--pair",
        nargs=2,
        default=["H", "X"],
        help="Two agent roles to analyze (default: H X).",
    )
    args = parser.parse_args()

    for path in discover_logs(args.log_dir):
        records = load_records(path)

        notes = [
            r for r in records
            if r.get("type") == "note"
        ]

        decisions = [
            r for r in records
            if r.get("type") == "decision"
        ]

        print(f"\n{'=' * 60}")
        print(f"FILE: {path.name}")
        print(f"{'=' * 60}")

        print("\n--- AGREEMENT DETECTOR ---")
        result = agreement_detector(notes, decisions, pair=tuple(args.pair))
        print(json.dumps(result, indent=2))

