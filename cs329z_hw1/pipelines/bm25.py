"""BM25 retrieval over a static corpus, using an inverted index."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import nsmallest
from math import log1p

from cs329z_hw1.tokenizer import tokenize


_K1 = 1.5
_B = 0.75


@dataclass
class BM25Index:
    postings: dict[str, dict[int, int]]
    document_lengths: list[int]
    average_length: float


def build_bm25_index(docs: list[str]) -> BM25Index:
    """Tokenize each document once and index its nonzero term frequencies."""
    postings: dict[str, dict[int, int]] = defaultdict(dict)
    document_lengths = []
    total_length = 0

    for doc_id, doc in enumerate(docs):
        tokens = tokenize(doc)
        length = len(tokens)
        document_lengths.append(length)
        total_length += length

        for term, frequency in Counter(tokens).items():
            postings[term][doc_id] = frequency

    average_length = total_length / len(document_lengths) if document_lengths else 0.0
    return BM25Index(postings, document_lengths, average_length)


def search_bm25(index: BM25Index, query: str, k: int) -> list[tuple[int, float]]:
    """Score documents in the query postings and return the best k matches."""
    if k <= 0 or not index.average_length:
        return []

    scores: dict[int, float] = defaultdict(float)
    document_count = len(index.document_lengths)

    for term in dict.fromkeys(tokenize(query)):
        term_postings = index.postings.get(term)
        if not term_postings:
            continue

        document_frequency = len(term_postings)
        idf = log1p((document_count - document_frequency + 0.5) / (document_frequency + 0.5))
        for doc_id, frequency in term_postings.items():
            relative_length = index.document_lengths[doc_id] / index.average_length
            length_norm = _K1 * (1 - _B + _B * relative_length)
            scores[doc_id] += idf * frequency * (_K1 + 1) / (frequency + length_norm)

    return nsmallest(k, scores.items(), key=lambda pair: (-pair[1], pair[0]))
