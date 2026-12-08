# World Cup 2026 Stochastic Predictor

[![Tests CI](https://github.com/Fernandohj/world-cup-stochastic-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/Fernandohj/world-cup-stochastic-predictor/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A modular Python statistical modeling engine built to forecast matches, track live knockout brackets, and evaluate betting value for the **2026 FIFA World Cup**.

Instead of relying on Monte Carlo noise or raw goal averages, the engine computes analytical match outcome matrices using a **bivariate Poisson model with Dixon-Coles low-score correlation**, **exponential time decay**, **opponent-strength goal adjustment**, **host-nation Home Field Advantage (HFA)**, **Bayesian-smoothed penalty shootout rates**, and **fractional Kelly Criterion stake sizing**.

---

## Core Methodology

- **Opponent-Adjusted Attack & Defense Strengths:** Official international matches since 2021 (excluding friendlies) are weighted by opponent FIFA ranking points relative to the global baseline (`1500`).
- **Exponential Time Decay:** Recent form is prioritized with a 2-year half-life (`730` days), with a `3x` weight multiplier for FIFA World Cup fixtures.
- **Bivariate Poisson + Dixon-Coles (1997):** Generates an exact `10 × 10` scoreline probability matrix and applies the Dixon-Coles adjustment ($\rho = -0.13$) to low-scoring outcomes (`0-0`, `1-0`, `0-1`, `1-1`) with non-negativity guards and renormalization.
- **Dynamic Host Advantage (HFA):** Neutral-venue scoring baselines are used for all non-host fixtures, while host nations (`Mexico`, `United States`, `Canada`) receive differentiated home multipliers.
- **Knockout & Penalty Shootout Model:** Integrates historical shootout data (`data/shootouts.csv`) with Bayesian prior smoothing to estimate true qualification probabilities in knockout ties.
- **Value Betting (Kelly Criterion):** Compares model-implied fair odds against bookmaker decimal odds to detect positive expected value (`+EV`) and calculate fractional Kelly stakes.
- **Live Tournament Tracking:** Reads completed 2026 World Cup results and shootouts from `data/results.csv` and `data/shootouts.csv`, fast-forwarding completed rounds and projecting remaining matches.

---

## Project Structure

```text
world-cup-stochastic-predictor/
├── data/
│   ├── results.csv                  # Historical international matches (1872–2026)
│   ├── shootouts.csv                # Historical penalty shootout outcomes
│   └── ranking_fifa.csv             # FIFA ranking points for the 48 qualified teams
├── src/
│   ├── core/
│   │   ├── config.py                # Groups, hosts, HFA multipliers, model parameters
│   │   ├── data_loader.py           # Safe CSV ingestion, mixed-date parser, name normalization
│   │   └── engine.py                # Dixon-Coles engine, penalty ratings, Kelly Criterion
│   └── cli/
│       ├── match_scanner.py         # Single-match 1X2 / goals scanner + Kelly value analysis
│       ├── knockout_scanner.py      # Knockout scanner (90 min + shootouts + Top 10 scores)
│       ├── tournament_simulator.py  # Live 2026 World Cup bracket tracker & simulator
│       └── audit_exporter.py        # Group-stage Excel audit generator
├── audits/
│   ├── README.md
│   ├── Auditoria_Jornada_1.xlsx     # Matchday 1 pre-match forecast audit
│   ├── Auditoria_Jornada_2.xlsx     # Matchday 2 pre-match forecast audit
│   └── Auditoria_Jornada_3.xlsx     # Matchday 3 pre-match forecast audit
├── tests/
│   └── test_engine.py               # Automated unit test suite (unittest)
├── .github/workflows/ci.yml         # GitHub Actions CI pipeline
├── requirements.txt
└── LICENSE
```

---

## Setup

```bash
git clone https://github.com/Fernandohj/world-cup-stochastic-predictor.git
cd world-cup-stochastic-predictor

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Usage

Run any CLI module from the repository root:

### 1. Live World Cup 2026 Bracket Simulator
```bash
python -m src.cli.tournament_simulator
```

### 2. Single-Match & Value Betting Scanner
```bash
python -m src.cli.match_scanner --home Netherlands --away Morocco --market 1 --odds 1.85 --bankroll 500
```

### 3. Knockout Tie Scanner (with Shootout Probabilities)
```bash
python -m src.cli.knockout_scanner --home Portugal --away Croatia --side home --odds 1.85 --bankroll 500
```

### 4. Export Group-Stage Audit Spreadsheets
```bash
python -m src.cli.audit_exporter --matchday 1
python -m src.cli.audit_exporter  # Full 72-match group stage
```

### 5. Run Automated Tests
```bash
python -m unittest discover -s tests -v
```

---

## Data Sources

- **International Football Results & Shootouts (`data/results.csv`, `data/shootouts.csv`):** Historical international matches compiled from [Mart Jürisoo's Kaggle dataset](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017), extended with 2026 World Cup fixtures.
- **FIFA Rankings (`data/ranking_fifa.csv`):** FIFA points table for the 48 participating national teams.
