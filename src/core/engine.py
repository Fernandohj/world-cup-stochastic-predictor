"""Bivariate Poisson Dixon-Coles match prediction engine and Kelly Criterion calculator."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import poisson

from .config import HOST_MULTIPLIERS, HOSTS, MODEL_CONFIG, ModelConfig
from .data_loader import (
    load_fifa_rankings,
    load_historical_results,
    load_shootouts,
    normalize_team_name,
)


@dataclass(frozen=True)
class MatchPrediction:
    """Analytical match forecast derived from the Dixon-Coles probability matrix."""

    team_a: str
    team_b: str
    scenario: str
    lambda_a: float
    lambda_b: float
    prob_a: float
    prob_draw: float
    prob_b: float
    over_1_5: float
    over_2_5: float
    btts: float
    clean_sheet_a: float
    clean_sheet_b: float
    top_scores: List[Tuple[int, int, float]]
    prob_penalties_a: float
    prob_penalties_b: float
    prob_advance_a: float
    prob_advance_b: float


@dataclass(frozen=True)
class ValueBetAnalysis:
    """Expected value and fractional Kelly stake recommendation."""

    model_prob: float
    fair_odds: float
    bookmaker_odds: float
    expected_value: float
    is_value_bet: bool
    kelly_fraction: float
    stake_pct: float
    stake_amount: float


def apply_dixon_coles(
    matrix: np.ndarray,
    lambda_a: float,
    lambda_b: float,
    rho: float = -0.13,
) -> np.ndarray:
    """Apply the Dixon-Coles (1997) low-score correlation adjustment and re-normalize."""
    adjusted = matrix.astype(float, copy=True)

    tau_00 = max(0.0, 1.0 - lambda_a * lambda_b * rho)
    tau_10 = max(0.0, 1.0 + lambda_b * rho)
    tau_01 = max(0.0, 1.0 + lambda_a * rho)
    tau_11 = max(0.0, 1.0 - rho)

    adjusted[0, 0] *= tau_00
    adjusted[1, 0] *= tau_10
    adjusted[0, 1] *= tau_01
    adjusted[1, 1] *= tau_11

    total = adjusted.sum()
    if total > 0:
        adjusted /= total
    return adjusted


def analyze_value_bet(
    model_prob: float,
    bookmaker_odds: float,
    bankroll: float,
    kelly_fraction: float = 0.5,
) -> ValueBetAnalysis:
    """Compute Expected Value (+EV) and recommended fractional Kelly Criterion stake.

    Args:
        model_prob: Model probability in [0, 1] (or [0, 100] if > 1).
        bookmaker_odds: Decimal odds offered by the bookmaker (must be > 1.0).
        bankroll: Total bankroll available.
        kelly_fraction: Multiplier applied to full Kelly (e.g., 0.5 for Half Kelly).
    """
    prob = model_prob / 100.0 if model_prob > 1.0 else float(model_prob)
    prob = min(max(prob, 0.0), 1.0)
    fair_odds = (1.0 / prob) if prob > 0 else float("inf")
    ev = (prob * bookmaker_odds) - 1.0

    if ev > 0 and bookmaker_odds > 1.0:
        b = bookmaker_odds - 1.0
        kelly_base = ((b * prob) - (1.0 - prob)) / b
        stake_pct = max(0.0, kelly_base * kelly_fraction)
        stake_amount = bankroll * stake_pct
        return ValueBetAnalysis(
            model_prob=prob,
            fair_odds=fair_odds,
            bookmaker_odds=bookmaker_odds,
            expected_value=ev,
            is_value_bet=True,
            kelly_fraction=kelly_fraction,
            stake_pct=stake_pct,
            stake_amount=stake_amount,
        )

    return ValueBetAnalysis(
        model_prob=prob,
        fair_odds=fair_odds,
        bookmaker_odds=bookmaker_odds,
        expected_value=ev,
        is_value_bet=False,
        kelly_fraction=kelly_fraction,
        stake_pct=0.0,
        stake_amount=0.0,
    )


class WorldCupPredictor:
    """Stochastic football predictor built on Dixon-Coles, time decay, and rival weighting."""

    def __init__(
        self,
        df_results: Optional[pd.DataFrame] = None,
        fifa_points: Optional[Dict[str, float]] = None,
        df_shootouts: Optional[pd.DataFrame] = None,
        config: ModelConfig = MODEL_CONFIG,
        as_of_date: Optional[pd.Timestamp] = None,
    ) -> None:
        self.config = config
        self.df_results = df_results.copy() if df_results is not None else load_historical_results()
        self.fifa_points = dict(fifa_points) if fifa_points is not None else load_fifa_rankings()
        self.df_shootouts = df_shootouts.copy() if df_shootouts is not None else load_shootouts()

        self.as_of_date = (
            pd.Timestamp(as_of_date)
            if as_of_date is not None
            else pd.Timestamp.today().normalize()
        )

        self.avg_home_goals: float = 1.0
        self.avg_away_goals: float = 1.0
        self.avg_neutral_goals: float = 1.0
        self.team_strengths: pd.DataFrame = pd.DataFrame()
        self.penalty_rates: Dict[str, float] = {}

        self._fit_strengths()
        self._fit_penalties()

    def _fit_strengths(self) -> None:
        cfg = self.config
        start_ts = pd.Timestamp(cfg.start_date)

        df = self.df_results[
            (self.df_results["date"] >= start_ts)
            & (self.df_results["date"] <= self.as_of_date)
            & (self.df_results["tournament"] != "Friendly")
        ].dropna(subset=["date", "home_score", "away_score"]).copy()

        df["home_pts"] = df["home_team"].map(self.fifa_points).fillna(cfg.default_fifa_points)
        df["away_pts"] = df["away_team"].map(self.fifa_points).fillna(cfg.default_fifa_points)

        df["adj_home_score"] = df["home_score"] * (df["away_pts"] / cfg.global_fifa_baseline)
        df["adj_away_score"] = df["away_score"] * (df["home_pts"] / cfg.global_fifa_baseline)

        days_elapsed = (self.as_of_date - df["date"]).dt.days.clip(lower=0)
        df["weight"] = 0.5 ** (days_elapsed / cfg.half_life_days)
        df.loc[df["tournament"] == "FIFA World Cup", "weight"] *= cfg.world_cup_weight

        self.avg_home_goals = float(np.average(df["adj_home_score"], weights=df["weight"]))
        self.avg_away_goals = float(np.average(df["adj_away_score"], weights=df["weight"]))
        self.avg_neutral_goals = (self.avg_home_goals + self.avg_away_goals) / 2.0

        def _weighted_home(group: pd.DataFrame) -> pd.Series:
            w = group["weight"]
            if w.sum() <= 0:
                return pd.Series({"gf_home": 0.0, "ga_home": 0.0})
            return pd.Series({
                "gf_home": float(np.average(group["adj_home_score"], weights=w)),
                "ga_home": float(np.average(group["adj_away_score"], weights=w)),
            })

        def _weighted_away(group: pd.DataFrame) -> pd.Series:
            w = group["weight"]
            if w.sum() <= 0:
                return pd.Series({"gf_away": 0.0, "ga_away": 0.0})
            return pd.Series({
                "gf_away": float(np.average(group["adj_away_score"], weights=w)),
                "ga_away": float(np.average(group["adj_home_score"], weights=w)),
            })

        home_stats = df.groupby("home_team").apply(_weighted_home, include_groups=False)
        away_stats = df.groupby("away_team").apply(_weighted_away, include_groups=False)

        strengths = pd.concat([home_stats, away_stats], axis=1).fillna(0.0)
        strengths["attack_neutral"] = (
            (strengths["gf_home"] / self.avg_home_goals)
            + (strengths["gf_away"] / self.avg_away_goals)
        ) / 2.0
        strengths["defense_neutral"] = (
            (strengths["ga_home"] / self.avg_away_goals)
            + (strengths["ga_away"] / self.avg_home_goals)
        ) / 2.0

        strengths["attack_neutral"] = strengths["attack_neutral"].replace(0.0, 1.0).fillna(1.0)
        strengths["defense_neutral"] = strengths["defense_neutral"].replace(0.0, 1.0).fillna(1.0)
        self.team_strengths = strengths

    def _fit_penalties(self) -> None:
        if self.df_shootouts.empty:
            self.penalty_rates = {}
            return

        df_p = self.df_shootouts
        if "date" in df_p.columns:
            df_p = df_p[df_p["date"].isna() | (df_p["date"] <= self.as_of_date)]

        appearances = df_p["home_team"].value_counts().add(
            df_p["away_team"].value_counts(), fill_value=0
        )
        wins = df_p["winner"].value_counts()

        prior = self.config.penalty_prior_weight
        rates: Dict[str, float] = {}
        for team, count in appearances.items():
            team_wins = float(wins.get(team, 0.0))
            rates[str(team)] = (team_wins + 0.5 * prior) / (float(count) + prior)
        self.penalty_rates = rates

    def get_host_bonus(self, team: str) -> float:
        return HOST_MULTIPLIERS.get(team, self.config.default_host_bonus)

    def get_penalty_probabilities(self, team_a: str, team_b: str) -> Tuple[float, float]:
        rate_a = self.penalty_rates.get(team_a, 0.5)
        rate_b = self.penalty_rates.get(team_b, 0.5)
        prob_a = (rate_a + (1.0 - rate_b)) / 2.0
        return prob_a, 1.0 - prob_a

    def _team_attack_defense(self, team: str) -> Tuple[float, float]:
        if team in self.team_strengths.index:
            row = self.team_strengths.loc[team]
            return float(row["attack_neutral"]), float(row["defense_neutral"])
        return 1.0, 1.0

    def predict_match(self, team_a: str, team_b: str, top_n: int = 10) -> MatchPrediction:
        """Compute full 1X2, goals, exact scoreline, and knockout advancement probabilities."""
        team_a = normalize_team_name(team_a)
        team_b = normalize_team_name(team_b)

        atk_a, def_a = self._team_attack_defense(team_a)
        atk_b, def_b = self._team_attack_defense(team_b)

        if team_a in HOSTS and team_b not in HOSTS:
            base_a, base_b = self.avg_home_goals, self.avg_away_goals
            bonus_a, bonus_b = self.get_host_bonus(team_a), 1.0
            scenario = f"{team_a} (Host) vs {team_b} (Away)"
        elif team_b in HOSTS and team_a not in HOSTS:
            base_a, base_b = self.avg_away_goals, self.avg_home_goals
            bonus_a, bonus_b = 1.0, self.get_host_bonus(team_b)
            scenario = f"{team_a} (Away) vs {team_b} (Host)"
        else:
            base_a = base_b = self.avg_neutral_goals
            bonus_a = bonus_b = 1.0
            scenario = f"{team_a} (Neutral) vs {team_b} (Neutral)"

        lambda_a = atk_a * def_b * base_a * bonus_a
        lambda_b = atk_b * def_a * base_b * bonus_b

        pts_a = self.fifa_points.get(team_a, self.config.default_fifa_points)
        pts_b = self.fifa_points.get(team_b, self.config.default_fifa_points)
        exp = self.config.fifa_ratio_exponent

        lambda_a *= (pts_a / pts_b) ** exp
        lambda_b *= (pts_b / pts_a) ** exp

        goals = np.arange(self.config.max_goals)
        raw_matrix = np.outer(poisson.pmf(goals, lambda_a), poisson.pmf(goals, lambda_b))
        prob_matrix = apply_dixon_coles(
            raw_matrix, lambda_a, lambda_b, rho=self.config.dixon_coles_rho
        )

        prob_a = float(np.tril(prob_matrix, -1).sum())
        prob_draw = float(np.trace(prob_matrix))
        prob_b = float(np.triu(prob_matrix, 1).sum())

        total_goals = np.add.outer(goals, goals)
        over_1_5 = float(prob_matrix[total_goals > 1.5].sum())
        over_2_5 = float(prob_matrix[total_goals > 2.5].sum())
        btts = float(prob_matrix[1:, 1:].sum())
        clean_sheet_a = float(prob_matrix[:, 0].sum())
        clean_sheet_b = float(prob_matrix[0, :].sum())

        flat_indices = np.argsort(prob_matrix.ravel())[::-1][:top_n]
        top_scores: List[Tuple[int, int, float]] = []
        for idx in flat_indices:
            ga, gb = np.unravel_index(idx, prob_matrix.shape)
            top_scores.append((int(ga), int(gb), float(prob_matrix[ga, gb])))

        pen_a, pen_b = self.get_penalty_probabilities(team_a, team_b)
        advance_a = prob_a + (prob_draw * pen_a)
        advance_b = prob_b + (prob_draw * pen_b)

        return MatchPrediction(
            team_a=team_a,
            team_b=team_b,
            scenario=scenario,
            lambda_a=float(lambda_a),
            lambda_b=float(lambda_b),
            prob_a=prob_a,
            prob_draw=prob_draw,
            prob_b=prob_b,
            over_1_5=over_1_5,
            over_2_5=over_2_5,
            btts=btts,
            clean_sheet_a=clean_sheet_a,
            clean_sheet_b=clean_sheet_b,
            top_scores=top_scores,
            prob_penalties_a=pen_a,
            prob_penalties_b=pen_b,
            prob_advance_a=advance_a,
            prob_advance_b=advance_b,
        )
