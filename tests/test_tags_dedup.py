from knowledge_base_mcp_server.ingestion.dedup import (
    NearDuplicateIndex,
    from_bytes,
    minhash,
    to_bytes,
)
from knowledge_base_mcp_server.ingestion.tags import canonicalize, normalize_tag, tags_search_text

ALIASES = {"sgd": "stochastic gradient descent"}


def test_normalize_tag():
    assert normalize_tag("SGD", ALIASES) == "stochastic gradient descent"
    assert normalize_tag("SGD") == "sgd"
    assert normalize_tag("Neural Networks") == "neural network"
    assert normalize_tag("  loss ") == "loss"
    assert normalize_tag("bias") == "bias"
    assert normalize_tag("Options Greeks") == "options greek"
    assert normalize_tag("strategies") == "strategy"


def test_canonicalize_dedups_and_limits():
    tags = canonicalize(
        ["Adam", "adam", "SGD", "stochastic gradient descent", "x"], ALIASES, limit=5
    )
    assert tags == ["adam", "stochastic gradient descent"]


def test_tags_search_text_includes_aliases():
    text = tags_search_text(["stochastic gradient descent"], ALIASES)
    assert "sgd" in text


def test_near_duplicates_detected_and_roundtrip():
    base = " ".join(f"word{i}" for i in range(200))
    near = base.replace("word100", "changed")
    other = " ".join(f"other{i}" for i in range(200))
    index = NearDuplicateIndex(0.9)
    index.add("a", from_bytes(to_bytes(minhash(base))))
    assert index.find(minhash(near)) == "a"
    assert index.find(minhash(other)) is None
