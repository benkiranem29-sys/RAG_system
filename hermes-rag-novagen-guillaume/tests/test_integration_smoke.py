from hermes_rag.agent_tools import verify_claim


def test_verify_claim_no_sources():
    out = verify_claim("x", [])
    assert out["ok"] is False
    assert out["confidence"] == 0.0
