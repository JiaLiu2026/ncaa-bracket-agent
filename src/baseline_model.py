"""Gradient-boosted baseline model for pairwise matchup prediction."""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss

from .features import FEATURE_COLUMNS, Team, build_training_frame, matchup_features


@dataclass
class BaselineModel:
    classifier: GradientBoostingClassifier

    def predict_proba(self, a: Team, b: Team) -> float:
        """Return P(A beats B)."""
        feats = matchup_features(a, b)
        x = np.array([[feats[c] for c in FEATURE_COLUMNS]])
        return float(self.classifier.predict_proba(x)[0, 1])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.classifier, f)

    @classmethod
    def load(cls, path: Path) -> "BaselineModel":
        with open(path, "rb") as f:
            return cls(classifier=pickle.load(f))


def train(
    games: pd.DataFrame,
    teams: pd.DataFrame,
    train_years: list[int],
    random_state: int = 2026,
) -> BaselineModel:
    """Train a gradient-boosted classifier on games from the given years."""
    frame = build_training_frame(games, teams)
    train_frame = frame[frame["year"].isin(train_years)]
    X = train_frame[FEATURE_COLUMNS].to_numpy()
    y = train_frame["label"].to_numpy()

    clf = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        random_state=random_state,
    )
    clf.fit(X, y)
    return BaselineModel(classifier=clf)


def evaluate(model: BaselineModel, games: pd.DataFrame, teams: pd.DataFrame, years: list[int]) -> dict:
    """Return accuracy and log-loss for the model on held-out tournaments."""
    frame = build_training_frame(games, teams)
    held = frame[frame["year"].isin(years)]
    if held.empty:
        return {"accuracy": None, "log_loss": None, "n_games": 0}

    X = held[FEATURE_COLUMNS].to_numpy()
    y = held["label"].to_numpy()
    p = model.classifier.predict_proba(X)[:, 1]

    return {
        "accuracy": float(accuracy_score(y, (p >= 0.5).astype(int))),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "n_games": int(len(y) / 2),  # dedupe the mirrored rows
    }
