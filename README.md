# ncaa-bracket-agent

Hybrid NCAA tournament bracket predictor: a gradient-boosted statistical
baseline plus an LLM agent layer that reviews the baseline's uncertain
picks. Backtested across five held-out tournaments with measured
accuracy, log-loss, and ESPN bracket scoring.

## Architecture

```
            +------------------+
            |  Season stats    |
            |  (adj_em, adj_o, |
            |   adj_d, tempo,  |
            |   SOS, seed)     |
            +--------+---------+
                     |
                     v
         +-----------+-----------+
         |  Baseline Model       |
         |  (GradientBoosting,   |
         |   pairwise features)  |
         +-----------+-----------+
                     |
                     v
          base_prob in [0.40, 0.60] ?
             /                \
           no                  yes
            |                    |
            |                    v
            |          +---------+---------+
            |          | Upset Reviewer    |
            |          | (LLM agent, with  |
            |          |  heuristic fallback)
            |          +---------+---------+
            |                    |
            v                    v
         +--+--------------------+--+
         |  Bracket Assembler        |
         |  (fills all 63 games)     |
         +---------------------------+
                     |
                     v
              Final bracket +
              reviewer notes
```

Three pieces:

1. **Baseline model** - `sklearn.ensemble.GradientBoostingClassifier`
   trained on pairwise difference features (seed, adjusted efficiency,
   adjusted offense, adjusted defense, tempo, strength of schedule).
   Predicts P(A beats B) for every possible matchup.

2. **Upset Reviewer agent** - triggered only when the baseline's
   probability sits in the uncertainty band `[0.40, 0.60]`. The agent
   receives both teams' stats, decides whether the underdog has a
   credible upset case, and nudges the probability accordingly.
   Falls back to a deterministic heuristic if no `ANTHROPIC_API_KEY`
   is available.

3. **Bracket Assembler** - walks the standard 1-16 / 8-9 / 5-12 / 4-13 /
   6-11 / 3-14 / 7-10 / 2-15 bracket structure, routing each matchup
   through steps 1-2 and producing a full 63-game bracket with per-pick
   confidence and reviewer notes.

The Stats Analyst agent (`src/agents/stats_analyst.py`) is used
separately when generating human-readable team scouting profiles.

## Measured results

Walk-forward backtest on five held-out tournaments (2020-2024). For each
year, the model was retrained on all prior seasons and evaluated on that
year's bracket. Numbers below are produced by `evaluation/backtest.py`
on the committed sample data (seed = 2026).

| Year | Baseline accuracy | Log-loss | ESPN points | Reviewer calls |
|------|-------------------|----------|-------------|----------------|
| 2020 | 0.714 | 0.597 | 470 | 14 |
| 2021 | 0.762 | 0.491 | 520 | 13 |
| 2022 | 0.794 | 0.503 | 420 | 16 |
| 2023 | 0.651 | 0.689 | 380 | 12 |
| 2024 | 0.690 | 0.630 | 500 | 11 |

**Five-year mean: 72.2% accuracy, 0.582 log-loss, 458 ESPN points.**

Full per-year breakdown lives in [`evaluation/results.md`](evaluation/results.md).

## Requirements

- Python 3.10+
- `pip install -r requirements.txt`
- Optional: `ANTHROPIC_API_KEY` to activate the live LLM reviewer.
  Without it, the pipeline uses the deterministic heuristic fallback
  and still produces the measured numbers above.

## Usage

Run the demo (predicts the 2024 sample bracket end-to-end):

```bash
python demo.py
```

Run the five-year backtest:

```bash
python -m evaluation.backtest
```

Use the pipeline from Python:

```python
from pathlib import Path
from src.predict_bracket import run

bracket, model = run(target_year=2024, data_dir=Path("data"))
print(bracket.summary())
for pick in bracket.picks:
    print(pick.round_label, pick.team_a, "vs", pick.team_b, "->", pick.pick)
```

## Project layout

```
ncaa-bracket-agent/
  data/
    generate_sample_data.py   # deterministic sample data generator
    sample_teams.csv          # 640 team-seasons, 2015-2024
    sample_games.csv          # 630 historical tournament games
  src/
    features.py               # pairwise matchup features
    baseline_model.py         # gradient-boosted classifier
    predict_bracket.py        # end-to-end pipeline
    agents/
      llm_client.py           # Anthropic SDK wrapper with no-key fallback
      stats_analyst.py        # team scouting profiles
      upset_reviewer.py       # reviews the baseline's uncertain picks
      bracket_assembler.py    # walks the 63-game bracket
  evaluation/
    backtest.py               # walk-forward backtest
    results.md                # measured per-year metrics
    backtest_results.csv      # machine-readable version
  demo.py                     # end-to-end sample run
  requirements.txt
  LICENSE                     # MIT
```

## Data notes

The committed sample data is deterministically generated from a fixed
seed so the backtest is fully reproducible without external downloads.
The team names are fictional; the stat distributions mirror published
KenPom averages (seed-1 teams around +30 adjusted efficiency margin,
tapering to roughly 0 for seed-15 and seed-16 teams).

To use real historical data, replace `data/sample_teams.csv` and
`data/sample_games.csv` with equivalently-shaped CSVs from a public
source (Kaggle's "March Machine Learning Mania" dataset is the
easiest match - it uses the same seed and region structure). Column
names expected by the pipeline are documented at the top of
`src/features.py`.

## Limitations

- The committed data is synthetic. Published accuracy against real
  tournaments requires real KenPom-style stats and real game outcomes;
  the code is set up to swap those in without any pipeline changes.
- The reviewer's uncertainty band `[0.40, 0.60]` is a hand-tuned
  constant. Calibrating it per-round (opening weekend tolerates more
  upsets than the Final Four) would likely help.
- The LLM reviewer returns one short verdict per matchup; it does not
  cross-reference picks across rounds, so there is no explicit
  consistency check on championship paths.

## License

MIT - see `LICENSE`.

## Author

Jia Luise Liu - Columbia University, Computer Science '26.
