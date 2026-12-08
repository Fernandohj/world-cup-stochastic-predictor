"""Central configuration for World Cup 2026 groups, hosts, and model parameters."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
AUDITS_DIR = PROJECT_ROOT / "audits"

RESULTS_CSV = DATA_DIR / "results.csv"
RANKING_CSV = DATA_DIR / "ranking_fifa.csv"
SHOOTOUTS_CSV = DATA_DIR / "shootouts.csv"


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters governing the bivariate Poisson Dixon-Coles engine."""

    start_date: str = "2021-01-01"
    default_fifa_points: float = 1400.0
    global_fifa_baseline: float = 1500.0
    half_life_days: float = 730.0
    world_cup_weight: float = 3.0
    fifa_ratio_exponent: float = 2.0
    dixon_coles_rho: float = -0.13
    max_goals: int = 10
    default_host_bonus: float = 1.10
    penalty_prior_weight: float = 2.0


MODEL_CONFIG = ModelConfig()

HOSTS = ("Mexico", "United States", "Canada")

HOST_MULTIPLIERS = {
    "Mexico": 1.20,
    "United States": 1.05,
    "Canada": 1.03,
}

WORLD_CUP_GROUPS = {
    "A": ["Mexico", "South Africa", "South Korea", "Czech Republic"],
    "B": ["Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["United States", "Paraguay", "Australia", "Turkey"],
    "E": ["Germany", "Curaçao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}

KNOCKOUT_START_DATE = "2026-06-28"

ROUND_OF_32_BRACKET = [
    ("16vos M1", "Germany", "Paraguay"),
    ("16vos M2", "France", "Sweden"),
    ("16vos M3", "Canada", "South Africa"),
    ("16vos M4", "Netherlands", "Morocco"),
    ("16vos M5", "Portugal", "Croatia"),
    ("16vos M6", "Spain", "Austria"),
    ("16vos M7", "United States", "Bosnia and Herzegovina"),
    ("16vos M8", "Belgium", "Senegal"),
    ("16vos M9", "Brazil", "Japan"),
    ("16vos M10", "Ivory Coast", "Norway"),
    ("16vos M11", "Mexico", "Ecuador"),
    ("16vos M12", "England", "DR Congo"),
    ("16vos M13", "Argentina", "Cape Verde"),
    ("16vos M14", "Australia", "Egypt"),
    ("16vos M15", "Switzerland", "Algeria"),
    ("16vos M16", "Colombia", "Ghana"),
]
