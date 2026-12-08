# Group Stage Audits

This folder stores pre-match Excel forecasts generated during the 2026 FIFA World Cup group stage (`Auditoria_Jornada_1.xlsx`, `Auditoria_Jornada_2.xlsx`, `Auditoria_Jornada_3.xlsx`).

Each spreadsheet logs the model's pre-match expected goals (`xG`), 1X2 probabilities, Over 2.5 goals, BTTS, and Top 3 exact scorelines alongside columns to record actual scores and bookmaker odds for post-match hit-rate and value-bet tracking.

To regenerate an audit spreadsheet from the current datasets:

```bash
python -m src.cli.audit_exporter --matchday 1
python -m src.cli.audit_exporter  # All 72 group-stage matches
```
