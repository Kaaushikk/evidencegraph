"""Corpus-fitted BM25 sparse vectors with a shared document/query tokenizer."""

import math
import re
import unicodedata
from collections import Counter

from qdrant_client.models import SparseVector

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
    ]
)
CONFIG = {
    "version": "bm25-v1",
    "tokenizer": "nfkc-casefold-alnum-stopwords-v1",
    "k1": 1.2,
    "b": 0.75,
}


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return [token for token in re.findall(r"[^\W_]+", normalized) if token not in STOPWORDS]


class BM25:
    def __init__(self, metadata: dict):
        if metadata["config"] != CONFIG:
            raise ValueError("Unsupported BM25 configuration")
        self.metadata = metadata
        self.vocabulary = {term: index for index, term in enumerate(metadata["vocabulary"])}
        self.frequencies = metadata["document_frequencies"]
        self.count = metadata["document_count"]
        self.average_length = metadata["average_length"]
        if (
            self.count <= 0
            or self.average_length <= 0
            or len(self.vocabulary) != len(self.frequencies)
        ):
            raise ValueError("Invalid BM25 statistics")

    @classmethod
    def fit(cls, texts: list[str]):
        if not texts:
            raise ValueError("Cannot fit BM25 to an empty corpus")
        documents = [tokenize(text) for text in texts]
        frequencies = Counter(term for document in documents for term in set(document))
        vocabulary = sorted(frequencies)
        return cls(
            {
                "config": CONFIG,
                "vocabulary": vocabulary,
                "document_frequencies": [frequencies[term] for term in vocabulary],
                "document_count": len(documents),
                "average_length": sum(map(len, documents)) / len(documents),
            }
        )

    def document_vector(self, text: str) -> SparseVector:
        terms = tokenize(text)
        weights = {}
        for term, frequency in Counter(terms).items():
            if term not in self.vocabulary:
                continue
            index = self.vocabulary[term]
            df = self.frequencies[index]
            idf = math.log(1 + (self.count - df + 0.5) / (df + 0.5))
            denominator = frequency + CONFIG["k1"] * (
                1 - CONFIG["b"] + CONFIG["b"] * len(terms) / self.average_length
            )
            weights[index] = idf * frequency * (CONFIG["k1"] + 1) / denominator
        indices = sorted(weights)
        return SparseVector(indices=indices, values=[weights[index] for index in indices])

    def query_vector(self, text: str) -> SparseVector:
        indices = sorted(
            {self.vocabulary[term] for term in tokenize(text) if term in self.vocabulary}
        )
        return SparseVector(indices=indices, values=[1.0] * len(indices))
