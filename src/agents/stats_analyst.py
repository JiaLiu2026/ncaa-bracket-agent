"""Stats Analyst: summarizes a team's season profile in natural language.

Used as the first stage of the agent pipeline. Each team gets a short
profile that downstream agents cite when reasoning about matchups.
"""
from __future__ import annotations

from ..features import Team
from .llm_client import call_claude

SYSTEM = (
    "You are a college basketball analyst. Given a team's season efficiency "
    "metrics, write a 2-sentence scouting profile. Be concrete and use the "
    "numbers provided. No speculation beyond what the numbers show."
)


def _heuristic_profile(team: Team) -> str:
    strength = "elite" if team.adj_em > 25 else "strong" if team.adj_em > 15 else "solid" if team.adj_em > 5 else "below-average"
    pace = "fast-paced" if team.tempo > 70 else "moderate-tempo" if team.tempo > 66 else "deliberate"
    offense = f"offense rated {team.adj_o:.1f}"
    defense = f"defense {team.adj_d:.1f}"
    return (
        f"{team.team} (#{team.seed} seed, {team.region}) is a {strength} team with "
        f"an adjusted efficiency margin of {team.adj_em:+.1f}. Profile: {pace}, "
        f"{offense}, {defense}, SOS {team.sos:+.1f}."
    )


def profile_team(team: Team) -> str:
    """Return a scouting profile for a single team."""
    user = (
        f"Team: {team.team}\n"
        f"Seed: #{team.seed} in the {team.region} region\n"
        f"Adjusted efficiency margin: {team.adj_em:+.2f}\n"
        f"Adjusted offense: {team.adj_o:.2f}\n"
        f"Adjusted defense: {team.adj_d:.2f}\n"
        f"Tempo (possessions/game): {team.tempo:.2f}\n"
        f"Strength of schedule: {team.sos:+.2f}\n"
    )
    llm = call_claude(SYSTEM, user, max_tokens=200)
    return llm if llm else _heuristic_profile(team)
