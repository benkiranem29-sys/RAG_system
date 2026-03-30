from hermes_rag.eval_metrics import ndcg_at_k


def test_ndcg_perfect_is_one():
    qrels = {1: 2, 2: 1}
    assert ndcg_at_k([1, 2], qrels, k=2) == 1.0
