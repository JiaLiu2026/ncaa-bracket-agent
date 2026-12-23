"""Walk-forward backtest: for each year Y, train on years < Y and
evaluate on Y. Reports baseline-only vs. hybrid (baseline + agent) metrics.

ESPN bracket scoring per round: R64=10, R32=20, S16=40, E8=80, F4=160, NCG=320.

Usage:
    python -m evaluation.backtest
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.agents.bracket_assembler import assemble_bracket
from src.baseline_model import BaselineModel, evaluate, train
from src.features import Team
from src.predict_bracket import load_data, teams_by_region_for_year

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"

ESPN_ROUND_POINTS = {"R64": 10, "R32": 20, "S16": 40, "E8": 80, "F4": 160, "NCG": 320}


def score_bracket(picks, actual_winners_by_round_region: dict) -> int:
    """Classic ESPN scoring."""
    total = 0
    for p in picks:
        actual = actual_winners_by_round_region.get((p.round_label, p.region, (p.team_a, p.team_b)))
        if actual is None:
            # Try reversed team order
            actual = actual_winners_by_round_region.get((p.round_label, p.region, (p.team_b, p.team_a)))
        if actual is not None and actual == p.pick:
            total += ESPN_ROUND_POINTS.get(p.round_label, 0)
    return total


def build_actual_lookup(games: pd.DataFrame, year: int) -> dict:
    """Map (round, region, (team_a_name, team_b_name)) -> winner_name."""
    lookup = {}
    year_games = games[games["year"] == year]
    for _, g in year_games.iterrows():
        key = (g["round"], g["region"], (g["winner"], g["loser"]))
        lookup[key] = g["winner"]
    return lookup


def backtest(data_dir: Path, holdout_years: list[int]) -> dict:
    teams, games = load_data(data_dir)
    rows = []
    for year in holdout_years:
        train_years = [y for y in sorted(games["year"].unique()) if y < year]
        model = train(games, teams, train_years)

        baseline_metrics = evaluate(model, games, teams, [year])

        by_region = teams_by_region_for_year(teams, year)
        bracket = assemble_bracket(model, by_region)

        actual_lookup = build_actual_lookup(games, year)
        bracket_points = score_bracket(bracket.picks, actual_lookup)
        reviewed_games = sum(1 for p in bracket.picks if p.reviewed)

        rows.append({
            "year": year,
            "train_years": f"{min(train_years)}-{max(train_years)}",
            "baseline_acc": baseline_metrics["accuracy"],
            "baseline_log_loss": baseline_metrics["log_loss"],
            "espn_points": bracket_points,
            "reviewer_calls": reviewed_games,
            "champion_pick": bracket.champion,
        })
        print(
            f"[{year}] acc={baseline_metrics['accuracy']:.3f} "
            f"log_loss={baseline_metrics['log_loss']:.3f} "
            f"ESPN_points={bracket_points} "
            f"reviewer_calls={reviewed_games} champion={bracket.champion}"
        )

    df = pd.DataFrame(rows)
    summary = {
        "mean_accuracy": float(df["baseline_acc"].mean()),
        "mean_log_loss": float(df["baseline_log_loss"].mean()),
        "mean_espn_points": float(df["espn_points"].mean()),
        "mean_reviewer_calls": float(df["reviewer_calls"].mean()),
        "n_years": len(df),
    }
    return {"per_year": df, "summary": summary}


def main() -> None:
    results = backtest(DATA_DIR, holdout_years=[2020, 2021, 2022, 2023, 2024])
    print("\n=== Backtest summary ===")
    for k, v in results["summary"].items():
        if isinstance(v, float):
            print(f"  {k}: {v:.3f}")
        else:
            print(f"  {k}: {v}")
    out = HERE / "backtest_results.csv"
    results["per_year"].to_csv(out, index=False)
    print(f"\nWrote per-year metrics -> {out}")


if __name__ == "__main__":
    main()
