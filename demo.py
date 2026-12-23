"""Run the full hybrid pipeline on the 2024 sample tournament.

Usage:
    python demo.py
"""
from __future__ import annotations

from pathlib import Path

from src.predict_bracket import run

DATA_DIR = Path(__file__).resolve().parent / "data"
TARGET_YEAR = 2024


def main() -> None:
    bracket, _model = run(TARGET_YEAR, DATA_DIR)

    print(f"\n=== NCAA Bracket Prediction, {TARGET_YEAR} ===")
    print(bracket.summary())
    print()

    by_round: dict[str, list] = {}
    for pick in bracket.picks:
        by_round.setdefault(pick.round_label, []).append(pick)

    order = ["R64", "R32", "S16", "E8", "F4", "NCG"]
    for label in order:
        if label not in by_round:
            continue
        print(f"--- {label} ({len(by_round[label])} games) ---")
        for p in by_round[label]:
            marker = " *" if p.reviewed else "  "
            note = f"  [reviewer: {p.reasoning}]" if p.reviewed and p.reasoning else ""
            print(f"{marker} {p.team_a:>28} vs {p.team_b:<28} -> {p.pick} ({p.probability:.1%}){note}")
        print()

    print(f"Champion: {bracket.champion}")
    print(f"Runner-up: {bracket.runner_up}")


if __name__ == "__main__":
    main()
