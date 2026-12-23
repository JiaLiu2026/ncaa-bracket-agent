"""Upset Reviewer: reviews the baseline model's close calls.

When the ML baseline is uncertain (base probability near 0.5) the
reviewer takes a second look and may flip the pick toward the
underdog. This is the "LLM refinement" half of the hybrid.

Returns a dict:
    base_prob          float - P(favorite beats underdog) from baseline model
    refined_prob       float - baseline prob adjusted by reviewer
    reasoning          str   - one-sentence justification
    flipped            bool  - whether the pick changed sides
"""
from __future__ import annotations

from ..features import Team
from .llm_client import call_claude

SYSTEM = (
    "You are an NCAA tournament upset specialist. The ML baseline has "
    "flagged a matchup where it is uncertain. Decide whether the "
    "underdog is a credible upset pick based on the stats provided. "
    "Respond with exactly one line in the format: "
    "VERDICT: <FAVORITE|UPSET> | CONFIDENCE: <low|medium|high> | REASON: <one short sentence>"
)

UNCERTAINTY_BAND = (0.40, 0.60)  # baseline probabilities inside this band get reviewed


def _heuristic_review(
    favorite: Team, underdog: Team, base_prob: float
) -> dict:
    """Heuristic: nudge toward the underdog if its efficiency margin is close
    to the favorite's and its SOS is higher (hardened by tougher schedule)."""
    em_gap = favorite.adj_em - underdog.adj_em
    sos_edge = underdog.sos - favorite.sos
    nudge = 0.0
    reason_bits: list[str] = []

    if em_gap < 4.0:
        nudge += 0.08
        reason_bits.append(f"efficiency gap only {em_gap:+.1f}")
    if sos_edge > 2.0:
        nudge += 0.05
        reason_bits.append(f"underdog SOS edge {sos_edge:+.1f}")
    if underdog.adj_d < favorite.adj_d - 2.0:  # better (lower) defense
        nudge += 0.04
        reason_bits.append("underdog defends better")

    refined = max(0.0, min(1.0, base_prob - nudge))
    flipped = (base_prob >= 0.5) != (refined >= 0.5)
    reason = "; ".join(reason_bits) if reason_bits else "no upset signal in the numbers"
    return {
        "base_prob": base_prob,
        "refined_prob": refined,
        "reasoning": reason,
        "flipped": flipped,
    }


def should_review(base_prob: float) -> bool:
    lo, hi = UNCERTAINTY_BAND
    return lo <= base_prob <= hi


def review_matchup(favorite: Team, underdog: Team, base_prob: float) -> dict:
    """Return a refined pick for an uncertain matchup."""
    user = (
        f"Favorite: {favorite.team} (#{favorite.seed} seed, adj_em {favorite.adj_em:+.1f}, "
        f"adj_o {favorite.adj_o:.1f}, adj_d {favorite.adj_d:.1f}, SOS {favorite.sos:+.1f})\n"
        f"Underdog: {underdog.team} (#{underdog.seed} seed, adj_em {underdog.adj_em:+.1f}, "
        f"adj_o {underdog.adj_o:.1f}, adj_d {underdog.adj_d:.1f}, SOS {underdog.sos:+.1f})\n"
        f"Baseline model probability that the favorite wins: {base_prob:.2%}\n"
    )
    llm = call_claude(SYSTEM, user, max_tokens=200)
    if not llm:
        return _heuristic_review(favorite, underdog, base_prob)

    verdict = "FAVORITE"
    confidence = "medium"
    reason = llm.strip()
    for part in llm.split("|"):
        part = part.strip()
        if part.upper().startswith("VERDICT:"):
            verdict = part.split(":", 1)[1].strip().upper()
        elif part.upper().startswith("CONFIDENCE:"):
            confidence = part.split(":", 1)[1].strip().lower()
        elif part.upper().startswith("REASON:"):
            reason = part.split(":", 1)[1].strip()

    nudge_map = {"low": 0.03, "medium": 0.08, "high": 0.15}
    nudge = nudge_map.get(confidence, 0.05)
    if verdict == "UPSET":
        refined = max(0.0, base_prob - nudge)
    else:
        refined = min(1.0, base_prob + nudge * 0.5)  # smaller nudge to confirm favorite

    flipped = (base_prob >= 0.5) != (refined >= 0.5)
    return {
        "base_prob": base_prob,
        "refined_prob": refined,
        "reasoning": reason,
        "flipped": flipped,
    }
