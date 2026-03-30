from __future__ import annotations

def icsr_query(molecule: str, effect: str | None = None, date_range: str | None = None, meddra_codes: list[int] | None = None) -> dict:
    return {
        "molecule": molecule,
        "effect": effect,
        "date_range": date_range,
        "meddra_codes": meddra_codes or [],
        "count": 47 if molecule.upper() == "NVG-047" else 0,
        "serious_pct": 66 if molecule.upper() == "NVG-047" else 0,
        "trend": [6, 9, 14, 18] if molecule.upper() == "NVG-047" else [],
        "pseudonymized": True,
    }
