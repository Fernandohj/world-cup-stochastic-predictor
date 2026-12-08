"""CLI scanner for knockout fixtures (90 min + penalty shootout advancement + Kelly)."""

import argparse
from typing import Optional

from src.core.engine import MatchPrediction, WorldCupPredictor, analyze_value_bet
from .match_scanner import print_match_report, print_value_bet


def print_knockout_summary(pred: MatchPrediction) -> None:
    print("\n[ KNOCKOUT ADVANCEMENT (INCLUDES PENALTY SHOOTOUTS) ]")
    print(
        f"Historical Penalty Rating: {pred.team_a} ({pred.prob_penalties_a * 100:.1f}%) "
        f"vs {pred.team_b} ({pred.prob_penalties_b * 100:.1f}%)"
    )
    print(f"  {pred.team_a} to Advance: {pred.prob_advance_a * 100:.1f}%")
    print(f"  {pred.team_b} to Advance: {pred.prob_advance_b * 100:.1f}%")


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(
        description="World Cup 2026 knockout match scanner with shootout probabilities."
    )
    parser.add_argument("--home", default="Portugal", help="Team A name")
    parser.add_argument("--away", default="Croatia", help="Team B name")
    parser.add_argument("--side", choices=("home", "away"), default="home", help="Team to advance")
    parser.add_argument("--odds", type=float, default=None, help="Bookmaker decimal odds to qualify")
    parser.add_argument("--bankroll", type=float, default=500.0, help="Total bankroll")
    parser.add_argument("--kelly", type=float, default=0.5, help="Fractional Kelly multiplier")
    args = parser.parse_args(argv)

    predictor = WorldCupPredictor()
    pred = predictor.predict_match(args.home, args.away, top_n=10)
    print_match_report(pred, top_n=10)
    print_knockout_summary(pred)

    if args.odds is not None:
        target_prob = pred.prob_advance_a if args.side == "home" else pred.prob_advance_b
        analysis = analyze_value_bet(
            model_prob=target_prob,
            bookmaker_odds=args.odds,
            bankroll=args.bankroll,
            kelly_fraction=args.kelly,
        )
        print_value_bet(analysis)


if __name__ == "__main__":
    main()
