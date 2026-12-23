"""Bracket Assembler: walks the 63-game tournament and fills in the picks.

Uses the baseline model for every matchup, routes uncertain picks
through the Upset Reviewer, and returns a full Bracket object.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..baseline_model import BaselineModel
from ..features import Team
from .upset_reviewer import review_matchup, should_review

FIRST_ROUND_PAIRS = [(1, 16), (8, 9), (5, 12), (4, 13), (6, 11), (3, 14), (7, 10), (2, 15)]
REGIONS = ["East", "West", "South", "Midwest"]


@dataclass
class Pick:
    round_label: str
    region: str
    team_a: str
    team_b: str
    pick: str
    probability: float
    reviewed: bool
    reasoning: str = ""


@dataclass
class Bracket:
    picks: list[Pick] = field(default_factory=list)
    champion: str = ""
    runner_up: str = ""
    final_four: list[str] = field(default_factory=list)

    def summary(self) -> str:
        reviewed_count = sum(1 for p in self.picks if p.reviewed)
        flipped_count = sum(1 for p in self.picks if p.reviewed and p.reasoning)
        return (
            f"Bracket: {len(self.picks)} games picked, "
            f"{reviewed_count} routed through upset reviewer. "
            f"Champion: {self.champion}. Final Four: {', '.join(self.final_four)}."
        )


def _pick_one(
    model: BaselineModel,
    a: Team,
    b: Team,
    round_label: str,
    region: str,
) -> tuple[Team, Pick]:
    """Pick one game. Returns (winner_team, pick_record)."""
    # Baseline probability that A beats B, from A's perspective
    p_a = model.predict_proba(a, b)

    reviewed = False
    reasoning = ""
    final_p_a = p_a

    if should_review(p_a):
        # Reviewer treats the higher-seeded team (lower seed number) as favorite
        favorite, underdog = (a, b) if a.seed <= b.seed else (b, a)
        # Convert baseline probability to the favorite's perspective
        base_fav_p = p_a if favorite is a else 1.0 - p_a
        result = review_matchup(favorite, underdog, base_fav_p)
        reviewed = True
        reasoning = result["reasoning"]
        # Translate refined probability back to A's perspective
        final_p_a = result["refined_prob"] if favorite is a else 1.0 - result["refined_prob"]

    winner = a if final_p_a >= 0.5 else b
    pick = Pick(
        round_label=round_label,
        region=region,
        team_a=a.team,
        team_b=b.team,
        pick=winner.team,
        probability=max(final_p_a, 1.0 - final_p_a),
        reviewed=reviewed,
        reasoning=reasoning,
    )
    return winner, pick


def assemble_bracket(
    model: BaselineModel,
    teams_by_region: dict[str, dict[int, Team]],
) -> Bracket:
    bracket = Bracket()
    region_winners: dict[str, Team] = {}

    for region in REGIONS:
        survivors: list[Team] = []
        for high, low in FIRST_ROUND_PAIRS:
            a = teams_by_region[region][high]
            b = teams_by_region[region][low]
            winner, pick = _pick_one(model, a, b, "R64", region)
            bracket.picks.append(pick)
            survivors.append(winner)

        for label in ["R32", "S16", "E8"]:
            next_round: list[Team] = []
            for i in range(0, len(survivors), 2):
                winner, pick = _pick_one(model, survivors[i], survivors[i + 1], label, region)
                bracket.picks.append(pick)
                next_round.append(winner)
            survivors = next_round

        region_winners[region] = survivors[0]
        bracket.final_four.append(survivors[0].team)

    # Final Four
    semifinalists = [region_winners["East"], region_winners["West"]], \
                    [region_winners["South"], region_winners["Midwest"]]
    finalists: list[Team] = []
    for pair in semifinalists:
        winner, pick = _pick_one(model, pair[0], pair[1], "F4", "FinalFour")
        bracket.picks.append(pick)
        finalists.append(winner)

    champion, pick = _pick_one(model, finalists[0], finalists[1], "NCG", "Championship")
    bracket.picks.append(pick)
    bracket.champion = champion.team
    bracket.runner_up = finalists[0].team if finalists[0] is not champion else finalists[1].team
    return bracket
