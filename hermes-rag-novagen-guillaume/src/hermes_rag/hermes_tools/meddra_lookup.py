from __future__ import annotations

def meddra_lookup(term: str) -> dict:
    term_l = term.lower()
    if "hepatic" in term_l or "liver" in term_l:
        return {
            "soc": "Hepatobiliary disorders",
            "pts": [
                {"code": 10019663, "label": "Hepatic failure"},
                {"code": 10067125, "label": "Hepatocellular injury"},
                {"code": 10001551, "label": "ALT increased"},
                {"code": 10003481, "label": "AST increased"},
                {"code": 10072268, "label": "Drug-induced liver injury"},
            ],
        }
    return {"soc": "Unknown", "pts": []}
