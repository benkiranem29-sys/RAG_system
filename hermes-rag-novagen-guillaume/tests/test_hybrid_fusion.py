from hermes_rag.retrieval_hybrid import hybrid_fuse


def test_hybrid_fusion_contains_union():
    text = [(1, 0.8), (2, 0.3)]
    vdr = [(2, 0.9), (3, 0.7)]
    fused = hybrid_fuse(text, vdr, alpha=0.5)
    ids = [x[0] for x in fused]
    assert set(ids) == {1, 2, 3}
