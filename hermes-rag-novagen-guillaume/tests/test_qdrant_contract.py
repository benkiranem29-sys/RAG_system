from hermes_rag.qdrant_store import QdrantConfig


def test_qdrant_config_defaults():
    cfg = QdrantConfig()
    assert cfg.url.startswith("http")
