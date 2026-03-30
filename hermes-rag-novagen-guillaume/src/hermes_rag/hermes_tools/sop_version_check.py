from __future__ import annotations

def sop_version_check(sop_ref: str) -> dict:
    return {
        "sop_ref": sop_ref,
        "current_version": "v3.2",
        "status": "current",
        "expiry_date": "2027-12-31",
    }
