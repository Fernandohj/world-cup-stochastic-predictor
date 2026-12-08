"""Export group-stage matchday forecasts to Excel audit spreadsheets."""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.core.config import AUDITS_DIR, WORLD_CUP_GROUPS
from src.core.engine import WorldCupPredictor

MATCHDAY_PAIRINGS: Dict[int, List[Tuple[int, int]]] = {
    1: [(0, 1), (2, 3)],
    2: [(0, 2), (3, 1)],
    3: [(0, 3), (1, 2)],
}


def build_matchday_audit(
    predictor: WorldCupPredictor,
    matchday: Optional[int] = None,
) -> pd.DataFrame:
    """Generate a tabular audit DataFrame for a specific matchday (1-3) or all group matches."""
    days = [matchday] if matchday in MATCHDAY_PAIRINGS else [1, 2, 3]
    rows: List[Dict[str, object]] = []

    for day in days:
        for group, teams in WORLD_CUP_GROUPS.items():
            for idx_a, idx_b in MATCHDAY_PAIRINGS[day]:
                pred = predictor.predict_match(teams[idx_a], teams[idx_b], top_n=3)
                top = [f"{ga}-{gb} ({p * 100:.1f}%)" for ga, gb, p in pred.top_scores[:3]]
                rows.append({
                    "Jornada": day,
                    "Grupo": group,
                    "Local": pred.team_a,
                    "Visita": pred.team_b,
                    "xG Local": round(pred.lambda_a, 2),
                    "xG Visita": round(pred.lambda_b, 2),
                    "% Gana Local": f"{pred.prob_a * 100:.1f}%",
                    "% Empate": f"{pred.prob_draw * 100:.1f}%",
                    "% Gana Visita": f"{pred.prob_b * 100:.1f}%",
                    "% Over 2.5": f"{pred.over_2_5 * 100:.1f}%",
                    "% Ambos Anotan": f"{pred.btts * 100:.1f}%",
                    "Top 1 Prediccion": top[0],
                    "Top 2 Prediccion": top[1],
                    "Top 3 Prediccion": top[2],
                    "[Llenar] Marcador Real": "",
                    "[Llenar] Acerto 1X2 (V/F)": "",
                    "[Llenar] Cuota Local": "",
                    "[Llenar] Cuota Empate": "",
                    "[Llenar] Cuota Visita": "",
                })
    return pd.DataFrame(rows)


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Export World Cup 2026 group-stage predictions to an Excel audit file."
    )
    parser.add_argument(
        "--matchday",
        type=int,
        choices=(1, 2, 3),
        default=None,
        help="Matchday to export (omit to export all 72 group matches).",
    )
    parser.add_argument("--output", type=Path, default=None, help="Destination .xlsx path.")
    args = parser.parse_args(argv)

    predictor = WorldCupPredictor()
    df = build_matchday_audit(predictor, matchday=args.matchday)

    default_name = (
        f"Auditoria_Jornada_{args.matchday}.xlsx"
        if args.matchday
        else "Auditoria_Fase_Grupos_Completa.xlsx"
    )
    out_path = args.output or (AUDITS_DIR / default_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(out_path, index=False)
    print(f"Exported {len(df)} matches to {out_path}")


if __name__ == "__main__":
    main()
