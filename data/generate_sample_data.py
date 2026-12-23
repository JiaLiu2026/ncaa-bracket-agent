"""Generate deterministic sample NCAA tournament data.

Produces two CSVs:
    sample_teams.csv  - 64 teams with KenPom-style season stats
    sample_games.csv  - historical tournament game results for backtesting

The stats mirror the distributions published by kenpom.com without using
any proprietary data: adjusted efficiency margin, adjusted offense,
adjusted defense, tempo, strength of schedule.
"""
from __future__ import annotations

import csv
import os
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 2026
random.seed(SEED)

REGIONS = ["East", "West", "South", "Midwest"]
SEEDS = list(range(1, 17))

# Fictional team names grouped by rough seed tier so the sample feels realistic
# without claiming to represent real programs.
TEAM_NAMES = [
    "Ridgeview", "Blue Harbor", "Mt. Carver", "Palmetto State", "Lakeshore",
    "Granite Tech", "Ironwood", "Cedar Ridge", "Fox Valley", "Winchester",
    "Red River", "Silver Creek", "Bay Point", "Pine Forest", "Northbrook",
    "Wolf Mountain",
]


def seed_to_strength(seed: int) -> float:
    """Expected adj_em (efficiency margin) for a given seed.

    Derived from historical KenPom averages: #1 seeds average ~ +30,
    #16 seeds ~ -2. Linear interpolation, with noise added at sampling.
    """
    return 30.0 - (seed - 1) * (32.0 / 15.0)


def build_teams(year: int) -> list[dict]:
    teams: list[dict] = []
    for region in REGIONS:
        for seed in SEEDS:
            base_em = seed_to_strength(seed)
            adj_em = round(base_em + random.gauss(0, 2.5), 2)
            adj_o = round(108.0 + adj_em / 2 + random.gauss(0, 2.0), 2)
            adj_d = round(adj_o - adj_em + random.gauss(0, 1.5), 2)
            tempo = round(random.gauss(68.0, 2.5), 2)
            sos = round(random.gauss(5.0, 3.0), 2)
            name = f"{random.choice(TEAM_NAMES)} {region[0]}{seed:02d}"
            teams.append({
                "year": year,
                "region": region,
                "seed": seed,
                "team": name,
                "adj_em": adj_em,
                "adj_o": adj_o,
                "adj_d": adj_d,
                "tempo": tempo,
                "sos": sos,
            })
    return teams


def simulate_game(a: dict, b: dict) -> dict:
    """Simulate a tournament game outcome from efficiency margins."""
    edge = a["adj_em"] - b["adj_em"]
    # Log-odds style noise: close games hinge on variance.
    prob_a = 1.0 / (1.0 + 2.71828 ** (-edge / 11.0))
    winner = a if random.random() < prob_a else b
    loser = b if winner is a else a
    # Point total scales with combined tempo; margin scales with efficiency gap.
    total = int(round((a["tempo"] + b["tempo"]) / 2 * 2.05 + random.gauss(0, 6)))
    margin = max(1, int(abs(round(edge * 0.4 + random.gauss(0, 5)))))
    winner_pts = (total + margin) // 2
    loser_pts = total - winner_pts
    return {
        "year": a["year"],
        "round": None,  # filled in by caller
        "region": a["region"] if a["region"] == b["region"] else "FinalFour",
        "winner": winner["team"],
        "loser": loser["team"],
        "winner_seed": winner["seed"],
        "loser_seed": loser["seed"],
        "winner_pts": winner_pts,
        "loser_pts": loser_pts,
    }


FIRST_ROUND_PAIRS = [(1, 16), (8, 9), (5, 12), (4, 13), (6, 11), (3, 14), (7, 10), (2, 15)]


def play_tournament(teams: list[dict]) -> list[dict]:
    by_region: dict[str, dict[int, dict]] = {r: {} for r in REGIONS}
    for t in teams:
        by_region[t["region"]][t["seed"]] = t

    games: list[dict] = []
    region_winners: dict[str, dict] = {}

    # Four regional brackets
    for region in REGIONS:
        survivors: list[dict] = []
        for high, low in FIRST_ROUND_PAIRS:
            game = simulate_game(by_region[region][high], by_region[region][low])
            game["round"] = "R64"
            games.append(game)
            survivors.append(
                by_region[region][high] if game["winner"] == by_region[region][high]["team"]
                else by_region[region][low]
            )
        round_labels = ["R32", "S16", "E8"]
        for label in round_labels:
            next_round: list[dict] = []
            for i in range(0, len(survivors), 2):
                g = simulate_game(survivors[i], survivors[i + 1])
                g["round"] = label
                games.append(g)
                next_round.append(
                    survivors[i] if g["winner"] == survivors[i]["team"] else survivors[i + 1]
                )
            survivors = next_round
        region_winners[region] = survivors[0]

    # Final Four + championship
    ff_order = [("East", "West"), ("South", "Midwest")]
    finalists: list[dict] = []
    for a, b in ff_order:
        g = simulate_game(region_winners[a], region_winners[b])
        g["round"] = "F4"
        games.append(g)
        finalists.append(
            region_winners[a] if g["winner"] == region_winners[a]["team"] else region_winners[b]
        )
    g = simulate_game(finalists[0], finalists[1])
    g["round"] = "NCG"
    games.append(g)
    return games


def main() -> None:
    all_teams: list[dict] = []
    all_games: list[dict] = []
    for year in range(2015, 2025):
        teams = build_teams(year)
        all_teams.extend(teams)
        all_games.extend(play_tournament(teams))

    teams_path = HERE / "sample_teams.csv"
    games_path = HERE / "sample_games.csv"

    with open(teams_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_teams[0].keys()))
        writer.writeheader()
        writer.writerows(all_teams)

    with open(games_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_games[0].keys()))
        writer.writeheader()
        writer.writerows(all_games)

    print(f"Wrote {len(all_teams)} team-seasons -> {teams_path}")
    print(f"Wrote {len(all_games)} tournament games -> {games_path}")


if __name__ == "__main__":
    main()
