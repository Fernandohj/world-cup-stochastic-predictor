"""Data ingestion, team-name normalization, and mixed-format date parsing."""

from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

from .config import KNOCKOUT_START_DATE, RANKING_CSV, RESULTS_CSV, SHOOTOUTS_CSV

TEAM_NAME_FIXES = {
    "CuraÃ§ao": "Curaçao",
    "Curacao": "Curaçao",
}


def normalize_team_name(name: object) -> str:
    """Clean whitespace and repair common UTF-8 mojibake in team names."""
    text = str(name).strip()
    return TEAM_NAME_FIXES.get(text, text)


def parse_mixed_dates(series: pd.Series) -> pd.Series:
    """Parse columns containing both ISO (YYYY-MM-DD) and DD/MM/YYYY dates."""
    text = series.astype(str).str.strip()
    iso_mask = text.str.match(r"^\d{4}-\d{2}-\d{2}$")
    slash_mask = text.str.match(r"^\d{1,2}/\d{1,2}/\d{4}$")

    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if iso_mask.any():
        parsed.loc[iso_mask] = pd.to_datetime(
            text.loc[iso_mask], format="%Y-%m-%d", errors="coerce"
        )
    if slash_mask.any():
        parsed.loc[slash_mask] = pd.to_datetime(
            text.loc[slash_mask], format="%d/%m/%Y", errors="coerce"
        )

    remaining = parsed.isna() & text.notna() & (text != "") & (text.str.lower() != "nan")
    if remaining.any():
        parsed.loc[remaining] = pd.to_datetime(
            text.loc[remaining], format="mixed", dayfirst=True, errors="coerce"
        )
    return parsed


def load_fifa_rankings(path: Optional[Path] = None) -> Dict[str, float]:
    """Load FIFA ranking points mapped by normalized team name."""
    csv_path = Path(path) if path else RANKING_CSV
    if not csv_path.exists():
        raise FileNotFoundError(f"FIFA ranking dataset not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")
    df = df.dropna(subset=["team", "points"]).copy()
    df["team"] = df["team"].map(normalize_team_name)
    df["points"] = pd.to_numeric(df["points"], errors="coerce")
    df = df.dropna(subset=["points"])
    return dict(zip(df["team"], df["points"].astype(float)))


def load_historical_results(path: Optional[Path] = None) -> pd.DataFrame:
    """Load international football results with parsed dates and clean team names."""
    csv_path = Path(path) if path else RESULTS_CSV
    if not csv_path.exists():
        raise FileNotFoundError(f"Historical results dataset not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")
    df["date"] = parse_mixed_dates(df["date"])
    df["home_team"] = df["home_team"].map(normalize_team_name)
    df["away_team"] = df["away_team"].map(normalize_team_name)
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce")
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce")
    return df


def load_shootouts(path: Optional[Path] = None) -> pd.DataFrame:
    """Load historical penalty shootout records."""
    csv_path = Path(path) if path else SHOOTOUTS_CSV
    if not csv_path.exists():
        return pd.DataFrame(columns=["date", "home_team", "away_team", "winner"])

    df = pd.read_csv(csv_path, encoding="utf-8")
    df["date"] = parse_mixed_dates(df["date"])
    for col in ("home_team", "away_team", "winner"):
        if col in df.columns:
            df[col] = df[col].map(normalize_team_name)
    return df


def load_world_cup_results(
    df_results: pd.DataFrame,
    year: int = 2026,
    knockout_start: str = KNOCKOUT_START_DATE,
) -> Tuple[Dict[Tuple[str, str], Tuple[int, int]], Dict[Tuple[str, str], Tuple[int, int]]]:
    """Extract completed FIFA World Cup results split into group and knockout dicts."""
    cutoff = pd.Timestamp(knockout_start)
    wc = df_results[
        (df_results["tournament"] == "FIFA World Cup")
        & (df_results["date"].dt.year == year)
    ].dropna(subset=["date", "home_score", "away_score"])

    group_results: Dict[Tuple[str, str], Tuple[int, int]] = {}
    knockout_results: Dict[Tuple[str, str], Tuple[int, int]] = {}

    for _, row in wc.iterrows():
        pair = (row["home_team"], row["away_team"])
        score = (int(row["home_score"]), int(row["away_score"]))
        if row["date"] < cutoff:
            group_results[pair] = score
        else:
            knockout_results[pair] = score

    return group_results, knockout_results
