"""End-to-end pipeline: train baseline, assemble bracket for a target year."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .agents.bracket_assembler import Bracket, assemble_bracket
from .baseline_model import BaselineModel, train
from .features import Team


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    teams = pd.read_csv(data_dir / "sample_teams.csv")
    games = pd.read_csv(data_dir / "sample_games.csv")
    return teams, games


def teams_by_region_for_year(teams: pd.DataFrame, year: int) -> dict[str, dict[int, Team]]:
    year_teams = teams[teams["year"] == year]
    by_region: dict[str, dict[int, Team]] = {}
    for _, row in year_teams.iterrows():
        by_region.setdefault(row["region"], {})[int(row["seed"])] = Team.from_row(row)
    return by_region


def run(target_year: int, data_dir: Path) -> tuple[Bracket, BaselineModel]:
    teams, games = load_data(data_dir)
    train_years = [y for y in sorted(games["year"].unique()) if y < target_year]
    model = train(games, teams, train_years)
    by_region = teams_by_region_for_year(teams, target_year)
    bracket = assemble_bracket(model, by_region)
    return bracket, model
