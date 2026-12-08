"""Unit tests for data loading, Dixon-Coles engine, Kelly sizing, and live bracket."""

import unittest

import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.cli.audit_exporter import build_matchday_audit
from src.cli.tournament_simulator import LiveTournamentSimulator
from src.core.config import WORLD_CUP_GROUPS
from src.core.data_loader import (
    load_fifa_rankings,
    load_historical_results,
    load_world_cup_results,
    normalize_team_name,
    parse_mixed_dates,
)
from src.core.engine import WorldCupPredictor, analyze_value_bet, apply_dixon_coles


class TestDataLoading(unittest.TestCase):
    def test_parse_mixed_dates_preserves_dayfirst_for_slash_dates(self) -> None:
        raw = pd.Series(["1872-11-30", "01/07/2026", "29/06/2026", "09/07/2026"])
        parsed = parse_mixed_dates(raw)
        self.assertEqual(parsed.iloc[0], pd.Timestamp("1872-11-30"))
        self.assertEqual(parsed.iloc[1], pd.Timestamp("2026-07-01"))
        self.assertEqual(parsed.iloc[2], pd.Timestamp("2026-06-29"))
        self.assertEqual(parsed.iloc[3], pd.Timestamp("2026-07-09"))

    def test_normalize_team_name_fixes_curacao_mojibake(self) -> None:
        self.assertEqual(normalize_team_name(" CuraÃ§ao "), "Curaçao")
        self.assertEqual(normalize_team_name("Curacao"), "Curaçao")

    def test_all_48_world_cup_teams_have_fifa_rankings(self) -> None:
        rankings = load_fifa_rankings()
        all_teams = [team for teams in WORLD_CUP_GROUPS.values() for team in teams]
        self.assertEqual(len(all_teams), 48)
        missing = [team for team in all_teams if team not in rankings]
        self.assertEqual(missing, [])
        self.assertAlmostEqual(rankings["Curaçao"], 1294.77, places=2)

    def test_world_cup_2026_results_split_cleanly_by_stage(self) -> None:
        df = load_historical_results()
        groups, knockouts = load_world_cup_results(df, year=2026)
        self.assertGreaterEqual(len(groups), 70)
        self.assertIn(("Germany", "Paraguay"), knockouts)
        self.assertIn(("France", "Morocco"), knockouts)


class TestDixonColesAndKelly(unittest.TestCase):
    def test_dixon_coles_marginals_and_non_negativity(self) -> None:
        goals = np.arange(20)
        lam_a, lam_b, rho = 1.8, 0.9, -0.13
        raw = np.outer(poisson.pmf(goals, lam_a), poisson.pmf(goals, lam_b))
        adj = apply_dixon_coles(raw, lam_a, lam_b, rho=rho)

        self.assertAlmostEqual(float(adj.sum()), 1.0, places=9)
        self.assertTrue(np.all(adj >= 0.0))
        # Exact Dixon-Coles property: tau(1,0) uses lambda_b and tau(0,1) uses lambda_a
        # so the sum of adjustments across all cells is 0 before renormalization.
        self.assertAlmostEqual(float(adj.sum(axis=1)[0]), float(raw.sum(axis=1)[0]), places=6)
        self.assertAlmostEqual(float(adj.sum(axis=0)[0]), float(raw.sum(axis=0)[0]), places=6)

    def test_dixon_coles_clamps_extreme_lambda_without_negative_probs(self) -> None:
        goals = np.arange(15)
        raw = np.outer(poisson.pmf(goals, 9.5), poisson.pmf(goals, 0.4))
        adj = apply_dixon_coles(raw, 9.5, 0.4, rho=-0.13)
        self.assertTrue(np.all(adj >= 0.0))
        self.assertAlmostEqual(float(adj.sum()), 1.0, places=9)

    def test_kelly_value_bet_positive_and_negative_edge(self) -> None:
        pos = analyze_value_bet(model_prob=0.60, bookmaker_odds=2.00, bankroll=1000.0, kelly_fraction=0.5)
        self.assertTrue(pos.is_value_bet)
        self.assertAlmostEqual(pos.expected_value, 0.20, places=6)
        self.assertAlmostEqual(pos.stake_pct, 0.10, places=6)
        self.assertAlmostEqual(pos.stake_amount, 100.0, places=4)

        neg = analyze_value_bet(model_prob=0.40, bookmaker_odds=2.00, bankroll=1000.0, kelly_fraction=0.5)
        self.assertFalse(neg.is_value_bet)
        self.assertEqual(neg.stake_amount, 0.0)


class TestPredictorAndTournament(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = WorldCupPredictor(as_of_date=pd.Timestamp("2026-07-09"))

    def test_neutral_match_is_symmetric(self) -> None:
        ab = self.predictor.predict_match("Spain", "France")
        ba = self.predictor.predict_match("France", "Spain")
        self.assertAlmostEqual(ab.prob_a + ab.prob_draw + ab.prob_b, 1.0, places=6)
        self.assertAlmostEqual(ab.prob_a, ba.prob_b, places=6)
        self.assertAlmostEqual(ab.prob_b, ba.prob_a, places=6)
        self.assertAlmostEqual(ab.prob_draw, ba.prob_draw, places=6)
        self.assertAlmostEqual(ab.prob_advance_a + ab.prob_advance_b, 1.0, places=6)

    def test_host_advantage_applies_to_mexico(self) -> None:
        pred = self.predictor.predict_match("Mexico", "South Africa")
        self.assertIn("(Host)", pred.scenario)
        self.assertGreater(pred.prob_a, pred.prob_b)

    def test_live_tournament_resolves_real_shootouts_and_finishes(self) -> None:
        sim = LiveTournamentSimulator(predictor=self.predictor)
        standings = sim.simulate_group_stage()
        self.assertEqual(len(standings), 48)

        winner_ger_par, _ = sim.resolve_knockout_tie("Germany", "Paraguay", "R32", verbose=False)
        self.assertEqual(winner_ger_par, "Paraguay")

        winner_ned_mar, _ = sim.resolve_knockout_tie("Netherlands", "Morocco", "R32", verbose=False)
        self.assertEqual(winner_ned_mar, "Morocco")

        champion = sim.run_live_bracket(verbose=False)
        self.assertIn(champion, self.predictor.fifa_points)

    def test_audit_builder_counts(self) -> None:
        df_md1 = build_matchday_audit(self.predictor, matchday=1)
        df_all = build_matchday_audit(self.predictor, matchday=None)
        self.assertEqual(len(df_md1), 24)
        self.assertEqual(len(df_all), 72)


if __name__ == "__main__":
    unittest.main()
