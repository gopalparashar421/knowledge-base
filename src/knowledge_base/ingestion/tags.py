"""Tag normalization into a controlled vocabulary: canonical lowercase singular forms, with
abbreviations mapped to their expansion."""

import re
from collections.abc import Iterable, Mapping

SEED_ALIASES: dict[str, str] = {
    "ml": "machine learning",
    "dl": "deep learning",
    "rl": "reinforcement learning",
    "nlp": "natural language processing",
    "llm": "large language model",
    "sgd": "stochastic gradient descent",
    "gd": "gradient descent",
    "lr": "learning rate",
    "mle": "maximum likelihood estimation",
    "kl divergence": "kullback-leibler divergence",
    "pca": "principal component analysis",
    "svm": "support vector machine",
    "cnn": "convolutional neural network",
    "rnn": "recurrent neural network",
    "lstm": "long short-term memory",
    "gru": "gated recurrent unit",
    "mlp": "multilayer perceptron",
    "relu": "rectified linear unit",
    "bn": "batch normalization",
    "vae": "variational autoencoder",
    "gan": "generative adversarial network",
    "lbfgs": "l-bfgs",
    "admm": "alternating direction method of multipliers",
    "lp": "linear programming",
    "qp": "quadratic programming",
    "iv": "implied volatility",
    "vol": "volatility",
    "pnl": "profit and loss",
    "oi": "open interest",
    "vwap": "volume weighted average price",
    "twap": "time weighted average price",
    "ohlc": "open high low close",
    "ohlcv": "open high low close volume",
    "bbo": "best bid and offer",
    "gbm": "geometric brownian motion",
    "cvar": "conditional value at risk",
    "ws": "websocket",
}

_KEEP_S_ENDINGS = ("ss", "us", "is", "as", "os", "ics", "sis")
_PUNCT = re.compile(r"[^\w\s\-+.#/]")


def _singular(word: str) -> str:
    if len(word) <= 3 or word.endswith(_KEEP_S_ENDINGS) or not word.endswith("s"):
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes")):
        return word[:-2]
    return word[:-1]


def normalize_tag(tag: str, aliases: Mapping[str, str] | None = None) -> str:
    aliases = SEED_ALIASES if aliases is None else aliases
    text = tag.strip().lower().replace("_", " ")
    text = _PUNCT.sub(" ", text)
    text = " ".join(text.split()).strip(" .-/")
    if not text:
        return ""
    if text in aliases:
        return aliases[text]
    words = text.split()
    words[-1] = _singular(words[-1])
    text = " ".join(words)
    return aliases.get(text, text)


def canonicalize(
    tags: Iterable[str], aliases: Mapping[str, str] | None = None, limit: int = 12
) -> list[str]:
    seen: dict[str, None] = {}
    for tag in tags:
        norm = normalize_tag(tag, aliases)
        if 2 <= len(norm) <= 60 and norm not in seen:
            seen[norm] = None
    return list(seen)[:limit]


def tags_search_text(tags: Iterable[str], aliases: Mapping[str, str] | None = None) -> str:
    """Text for the tag BM25 vector: canonical tags plus every alias that maps to them, so a
    query using either form matches."""
    aliases = SEED_ALIASES if aliases is None else aliases
    reverse: dict[str, list[str]] = {}
    for alias, canonical in aliases.items():
        reverse.setdefault(canonical, []).append(alias)
    parts = []
    for tag in tags:
        parts.append(tag)
        parts.extend(reverse.get(tag, []))
    return " ; ".join(parts)
