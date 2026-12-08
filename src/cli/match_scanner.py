"""CLI scanner for single matches (group stage / 90-minute markets + Kelly Value Betting)."""

import argparse
from typing import Optional

from src.core.engine import MatchPrediction, ValueBetAnalysis, WorldCupPredictor, analyze_value_bet


def print_match_report(pred: MatchPrediction, top_n: int = 10) -> None:
    print(f"\n[ MATCH SCANNER (DIXON-COLES): {pred.scenario} ]")
    print(f"Expected Goals (xG): {pred.team_a} {pred.lambda_a:.2f} - {pred.lambda_b:.2f} {pred.team_b}")
    print(
        f"1X2 (90 min): [1] {pred.team_a} {pred.prob_a * 100:.1f}% | "
        f"[X] Draw {pred.prob_draw * 100:.1f}% | "
        f"[2] {pred.team_b} {pred.prob_b * 100:.1f}%"
    )
    print(
        f"Goals Markets: >1.5 ({pred.over_1_5 * 100:.1f}%) | "
        f">2.5 ({pred.over_2_5 * 100:.1f}%) | "
        f"BTTS ({pred.btts * 100:.1f}%)"
    )
    print(
        f"Clean Sheet: {pred.team_a} ({pred.clean_sheet_a * 100:.1f}%) | "
        f"{pred.team_b} ({pred.clean_sheet_b * 100:.1f}%)"
    )
    print(f"\nTop {min(top_n, len(pred.top_scores))} Exact Scorelines:")
    for rank, (ga, gb, prob) in enumerate(pred.top_scores[:top_n], 1):
        print(f"  {rank}. {ga} - {gb} ({prob * 100:.1f}%)")


def print_value_bet(analysis: ValueBetAnalysis) -> None:
    print("\n[ FINANCIAL ANALYSIS (KELLY CRITERION) ]")
    print(f"Model Probability: {analysis.model_prob * 100:.1f}%")
    print(f"Fair Odds:         {analysis.fair_odds:.2f}")
    print(f"Bookmaker Odds:    {analysis.bookmaker_odds:.2f}")
    if analysis.is_value_bet:
        print(f"VALUE BET DETECTED (Edge: +{analysis.expected_value * 100:.1f}%)")
        print(
            f"Kelly {analysis.kelly_fraction:.2f}x Stake: "
            f"{analysis.stake_pct * 100:.1f}% of bankroll (${analysis.stake_amount:.2f})"
        )
    else:
        print(f"NO MATHEMATICAL EDGE (EV: {analysis.expected_value * 100:.1f}%) -> DO NOT BET")


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(
        description="World Cup 2026 single-match Dixon-Coles scanner and Kelly calculator."
    )
    parser.add_argument("--home", default="Netherlands", help="Team A name")
    parser.add_argument("--away", default="Morocco", help="Team B name")
    parser.add_argument("--market", choices=("1", "X", "2", "over25", "btts"), default="1")
    parser.add_argument("--odds", type=float, default=None, help="Bookmaker decimal odds")
    parser.add_argument("--bankroll", type=float, default=500.0, help="Total bankroll")
    parser.add_argument("--kelly", type=float, default=0.5, help="Fractional Kelly multiplier")
    parser.add_argument("--top", type=int, default=10, help="Number of exact scorelines to display")
    args = parser.parse_args(argv)

    predictor = WorldCupPredictor()
    pred = predictor.predict_match(args.home, args.away, top_n=args.top)
    print_match_report(pred, top_n=args.top)

    if args.odds is not None:
        market_map = {
            "1": pred.prob_a,
            "X": pred.prob_draw,
            "2": pred.prob_b,
            "over25": pred.over_2_5,
            "btts": pred.btts,
        }
        analysis = analyze_value_bet(
            model_prob=market_map[args.market],
            bookmaker_odds=args.odds,
            bankroll=args.bankroll,
            kelly_fraction=args.kelly,
        )
        print_value_bet(analysis)


if __name__ == "__main__":
    main()
