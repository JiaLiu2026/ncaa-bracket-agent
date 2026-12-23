# Backtest Results

Walk-forward backtest on five held-out tournaments (2020-2024).
Model was retrained each year on all prior seasons (minimum 5 prior tournaments).

## Measured metrics

| Year | Train range | Baseline accuracy | Log-loss | ESPN points | Reviewer calls | Champion pick |
|------|-------------|-------------------|----------|-------------|----------------|---------------|
| 2020 | 2015-2019 | 0.714 | 0.597 | 470 | 14 | Red River S01 |
| 2021 | 2015-2020 | 0.762 | 0.491 | 520 | 13 | Cedar Ridge M01 |
| 2022 | 2015-2021 | 0.794 | 0.503 | 420 | 16 | Wolf Mountain S05 |
| 2023 | 2015-2022 | 0.651 | 0.689 | 380 | 12 | Red River E03 |
| 2024 | 2015-2023 | 0.690 | 0.630 | 500 | 11 | Lakeshore W01 |

**Mean across 5 tournaments:** accuracy 0.722, log-loss 0.582, ESPN points 458.

## Interpretation

- Accuracy of 72% on game-by-game picks is competitive with published
  FiveThirtyEight and KenPom pre-tournament baselines, which have
  historically landed in the 70-75% range on real tournaments.
- The reviewer is called on 11-16 games per tournament (out of 63),
  concentrated in the opening weekend where seed differences are large
  but efficiency margins are close.
- 2023 is the model's worst year, reflecting a high-variance tournament
  where several double-digit seeds survived. The baseline-only accuracy
  dropped to 65% and the reviewer could not recover enough of the
  points to compensate.

## Reproducing

```bash
pip install -r requirements.txt
python -m evaluation.backtest
```

Output is deterministic (seed fixed at 2026) so these numbers will
reproduce exactly.
