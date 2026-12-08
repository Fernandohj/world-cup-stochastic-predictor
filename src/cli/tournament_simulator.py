"""Live World Cup 2026 tournament tracker and knockout bracket simulator."""

import itertools
from typing import Dict, Optional, Tuple

import pandas as pd

from src.core.config import KNOCKOUT_START_DATE, ROUND_OF_32_BRACKET, WORLD_CUP_GROUPS
from src.core.data_loader import load_world_cup_results
from src.core.engine import WorldCupPredictor


class LiveTournamentSimulator:
    """Combines completed 2026 World Cup results with Dixon-Coles projections for pending ties."""

    def __init__(self, predictor: Optional[WorldCupPredictor] = None) -> None:
        self.predictor = predictor or WorldCupPredictor()
        self.group_results, self.knockout_results = load_world_cup_results(
            self.predictor.df_results,
            year=2026,
            knockout_start=KNOCKOUT_START_DATE,
        )

    def _find_shootout_winner_2026(self, team_a: str, team_b: str) -> Optional[str]:
        df_p = self.predictor.df_shootouts
        if df_p.empty:
            return None
        mask = (
            ((df_p["home_team"] == team_a) & (df_p["away_team"] == team_b))
            | ((df_p["home_team"] == team_b) & (df_p["away_team"] == team_a))
        ) & (df_p["date"] >= pd.Timestamp(KNOCKOUT_START_DATE))
        matches = df_p[mask]
        if matches.empty:
            return None
        return str(matches.iloc[-1]["winner"])

    def simulate_group_stage(self) -> pd.DataFrame:
        """Compute group standings using actual 2026 results and xPoints for pending matches."""
        standings: Dict[str, Dict[str, object]] = {
            team: {"Group": group, "xPts": 0.0, "xGD": 0.0}
            for group, teams in WORLD_CUP_GROUPS.items()
            for team in teams
        }

        for group, teams in WORLD_CUP_GROUPS.items():
            for team_a, team_b in itertools.combinations(teams, 2):
                if (team_a, team_b) in self.group_results:
                    ga, gb = self.group_results[(team_a, team_b)]
                    played = True
                elif (team_b, team_a) in self.group_results:
                    gb, ga = self.group_results[(team_b, team_a)]
                    played = True
                else:
                    ga = gb = 0
                    played = False

                if played:
                    pts_a = 3.0 if ga > gb else (1.0 if ga == gb else 0.0)
                    pts_b = 3.0 if gb > ga else (1.0 if ga == gb else 0.0)
                    standings[team_a]["xPts"] += pts_a
                    standings[team_b]["xPts"] += pts_b
                    standings[team_a]["xGD"] += float(ga - gb)
                    standings[team_b]["xGD"] += float(gb - ga)
                else:
                    pred = self.predictor.predict_match(team_a, team_b, top_n=3)
                    standings[team_a]["xPts"] += (pred.prob_a * 3.0) + pred.prob_draw
                    standings[team_b]["xPts"] += (pred.prob_b * 3.0) + pred.prob_draw
                    standings[team_a]["xGD"] += pred.lambda_a - pred.lambda_b
                    standings[team_b]["xGD"] += pred.lambda_b - pred.lambda_a

        df = pd.DataFrame.from_dict(standings, orient="index")
        df.index.name = "Team"
        return df.sort_values(by=["Group", "xPts", "xGD"], ascending=[True, False, False])

    def resolve_knockout_tie(
        self, team_a: str, team_b: str, round_label: str, verbose: bool = True
    ) -> Tuple[str, str]:
        """Resolve a knockout tie via real 2026 results/shootouts or Dixon-Coles projection."""
        played = False
        ga = gb = 0

        if (team_a, team_b) in self.knockout_results:
            ga, gb = self.knockout_results[(team_a, team_b)]
            played = True
        elif (team_b, team_a) in self.knockout_results:
            gb, ga = self.knockout_results[(team_b, team_a)]
            played = True

        real_pen_winner = self._find_shootout_winner_2026(team_a, team_b)
        if real_pen_winner and not played:
            played = True

        if played:
            if ga > gb:
                winner, loser = team_a, team_b
                detail = f"{team_a} {ga} - {gb} {team_b}"
            elif gb > ga:
                winner, loser = team_b, team_a
                detail = f"{team_a} {ga} - {gb} {team_b}"
            elif real_pen_winner:
                winner = real_pen_winner
                loser = team_b if winner == team_a else team_a
                detail = f"{team_a} {ga} - {gb} {team_b} | Penalties: {winner}"
            else:
                pen_a, pen_b = self.predictor.get_penalty_probabilities(team_a, team_b)
                winner = team_a if pen_a >= pen_b else team_b
                loser = team_b if winner == team_a else team_a
                detail = f"{team_a} {ga} - {gb} {team_b} | Simulated Penalties: {winner}"

            if verbose:
                print(f"[COMPLETED] {round_label}: {detail} -> Advanced: {winner}")
            return winner, loser

        pred = self.predictor.predict_match(team_a, team_b, top_n=3)
        winner = team_a if pred.prob_advance_a >= pred.prob_advance_b else team_b
        loser = team_b if winner == team_a else team_a

        if verbose:
            print(f"\n[PENDING SIMULATION] {round_label}: {team_a} vs {team_b}")
            print(
                f"  90 Min:   [1] {pred.prob_a * 100:.1f}% | "
                f"[X] {pred.prob_draw * 100:.1f}% | "
                f"[2] {pred.prob_b * 100:.1f}%"
            )
            print(
                f"  Advance:  {team_a} ({pred.prob_advance_a * 100:.1f}%) "
                f"vs {team_b} ({pred.prob_advance_b * 100:.1f}%) -> {winner}"
            )
            print(
                f"  Markets:  >1.5 ({pred.over_1_5 * 100:.1f}%) | "
                f">2.5 ({pred.over_2_5 * 100:.1f}%) | "
                f"BTTS ({pred.btts * 100:.1f}%)"
            )
            top_str = ", ".join(
                f"{m_a}-{m_b} ({p * 100:.1f}%)" for m_a, m_b, p in pred.top_scores
            )
            print(f"  Top 3:    {top_str}")

        return winner, loser

    def run_live_bracket(self, verbose: bool = True) -> str:
        """Run the full World Cup 2026 knockout bracket and return the projected champion."""
        if verbose:
            print("Starting World Cup 2026 Live Bracket Simulation (Dixon-Coles)...")
            print("\n[ ROUND OF 32 ]")

        r32_winners = []
        for label, team_a, team_b in ROUND_OF_32_BRACKET:
            winner, _ = self.resolve_knockout_tie(team_a, team_b, label, verbose=verbose)
            r32_winners.append(winner)

        if verbose:
            print("\n[ ROUND OF 16 ]")
        r16_winners = []
        for idx in range(0, 16, 2):
            winner, _ = self.resolve_knockout_tie(
                r32_winners[idx],
                r32_winners[idx + 1],
                f"Octavos O{idx // 2 + 1}",
                verbose=verbose,
            )
            r16_winners.append(winner)

        if verbose:
            print("\n[ QUARTER-FINALS ]")
        qf_winners = []
        for idx in range(0, 8, 2):
            winner, _ = self.resolve_knockout_tie(
                r16_winners[idx],
                r16_winners[idx + 1],
                f"Cuartos C{idx // 2 + 1}",
                verbose=verbose,
            )
            qf_winners.append(winner)

        if verbose:
            print("\n[ SEMI-FINALS ]")
        sf1, _ = self.resolve_knockout_tie(qf_winners[0], qf_winners[1], "Semifinal S1", verbose=verbose)
        sf2, _ = self.resolve_knockout_tie(qf_winners[2], qf_winners[3], "Semifinal S2", verbose=verbose)

        if verbose:
            print("\n[ FINAL ]")
        champion, _ = self.resolve_knockout_tie(sf1, sf2, "FINAL", verbose=verbose)

        if verbose:
            print(f"\nPROJECTED WORLD CHAMPION: {champion.upper()}")
        return champion


def main() -> None:
    simulator = LiveTournamentSimulator()
    simulator.run_live_bracket(verbose=True)


if __name__ == "__main__":
    main()
