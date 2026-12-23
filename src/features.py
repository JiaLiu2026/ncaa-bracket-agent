"""Feature engineering for pairwise matchup prediction.

A matchup is represented as a vector of pairwise differences between
team A and team B. The model predicts P(A beats B).
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


FEATURE_COLUMNS = [
    "seed_diff",
    "adj_em_diff",
    "adj_o_diff",
    "adj_d_diff",
    "tempo_diff",
    "sos_diff",
]


@dataclass
class Team:
    year: int
    region: str
    seed: int
    team: str
    adj_em: float
    adj_o: float
    adj_d: float
    tempo: float
    sos: float

    @classmethod
    def from_row(cls, row: pd.Series) -> "Team":
        return cls(
            year=int(row["year"]),
            region=row["region"],
            seed=int(row["seed"]),
            team=row["team"],
            adj_em=float(row["adj_em"]),
            adj_o=float(row["adj_o"]),
            adj_d=float(row["adj_d"]),
            tempo=float(row["tempo"]),
            sos=float(row["sos"]),
        )


def matchup_features(a: Team, b: Team) -> dict[str, float]:
    """Pairwise difference features for A vs B.

    Positive values mean A is the stronger side on that dimension.
    adj_d is inverted because lower defensive rating is better.
    """
    return {
        "seed_diff": b.seed - a.seed,  # positive = A is higher seeded
        "adj_em_diff": a.adj_em - b.adj_em,
        "adj_o_diff": a.adj_o - b.adj_o,
        "adj_d_diff": b.adj_d - a.adj_d,
        "tempo_diff": a.tempo - b.tempo,
        "sos_diff": a.sos - b.sos,
    }


def build_training_frame(games: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    """Expand each tournament game into two training rows (A beats B and B loses to A).

    This doubles the training signal and removes winner/loser ordering bias.
    """
    team_lookup: dict[tuple[int, str], Team] = {
        (int(r["year"]), r["team"]): Team.from_row(r) for _, r in teams.iterrows()
    }

    rows: list[dict] = []
    for _, g in games.iterrows():
        year = int(g["year"])
        winner = team_lookup.get((year, g["winner"]))
        loser = team_lookup.get((year, g["loser"]))
        if winner is None or loser is None:
            continue
        feats_wl = matchup_features(winner, loser)
        feats_wl["label"] = 1
        feats_wl["year"] = year
        feats_wl["round"] = g["round"]
        rows.append(feats_wl)

        feats_lw = matchup_features(loser, winner)
        feats_lw["label"] = 0
        feats_lw["year"] = year
        feats_lw["round"] = g["round"]
        rows.append(feats_lw)

    return pd.DataFrame(rows)
