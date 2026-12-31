from ingest.config import load_settings
from ingest.embed import embed_texts


def test_local_embeddings_are_deterministic_and_normalized() -> None:
    settings = load_settings(embedding_provider="local")
    first = embed_texts(["SKU-1234 warranty"], settings)[0]
    second = embed_texts(["SKU-1234 warranty"], settings)[0]
    other = embed_texts(["unrelated passage"], settings)[0]
    assert first == second
    assert first != other
    assert len(first) == settings.embedding_dim
    norm = sum(value * value for value in first) ** 0.5
    assert abs(norm - 1.0) < 1e-5
