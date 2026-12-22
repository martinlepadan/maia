"""Encoding of passage and queries: dense and sparse vector (BGE-M3)"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatMatrix = NDArray[np.float32]
"""(n, d) matrix of vectors, a row per text."""


@dataclass(frozen=True)
class SparseVector:
    """Sparse vector : Only indexes of non null weights are kept"""

    indices: list[int]
    values: list[float]


@dataclass(frozen=True)
class Encoded:
    """Encoding of a list of texts"""

    dense: FloatMatrix
    sparse: list[SparseVector]


EncodeFn = Callable[[list[str]], Encoded]


def l2_normalize(vectors: FloatMatrix) -> FloatMatrix:
    """Normalize each row with its euclidean norm"""
    row_norm = np.linalg.norm(vectors, ord=2, axis=1) + 1e-8
    return vectors / row_norm[:, np.newaxis]


def cosine_scores(queries: FloatMatrix, docs: FloatMatrix) -> FloatMatrix:
    """Cosine similarity for each pair query, document"""
    return l2_normalize(queries) @ l2_normalize(docs).T


def to_sparse_vector(weights: Mapping[str, float] | Mapping[int, float]) -> SparseVector:
    """Convert lexical weights of BGE-M3 as SparseVector (drop negative or null weights)"""
    weights_keys_as_int = {int(k): v for k, v in weights.items() if v > 0}
    sorted_weights = dict(sorted(weights_keys_as_int.items()))
    return SparseVector(indices=list(sorted_weights.keys()), values=list(sorted_weights.values()))


def sparse_dot(a: SparseVector, b: SparseVector) -> float:
    """
    Dot product between two sparses vectors.
    Corresponds to the lexical score of BGE-M3 between a query and an excerpt
    """
    common_idx = set(a.indices).intersection(b.indices)
    sparse_idx_a = [a.indices.index(value) for value in common_idx]
    sparse_idx_b = [b.indices.index(value) for value in common_idx]
    return sum(
        a.values[idx_a] * b.values[idx_b]
        for idx_a, idx_b in zip(sparse_idx_a, sparse_idx_b, strict=True)
    )


def encode_in_batches(texts: Sequence[str], encode: EncodeFn, batch_size: int = 32) -> Encoded:
    """
    Encode batchs of texts (of at most `batch_size` texts).
    We sort texts by length before encoding to minimize padding within a batch
    """
    if batch_size < 1:
        raise ValueError("`batch_size` must be greater than 1")

    if len(texts) == 0:
        return Encoded(dense=np.zeros((0, 0), dtype=np.float32), sparse=[])

    lengths = [len(text) for text in texts]
    order = np.argsort(
        -np.asarray(lengths), kind="stable"
    )  # get the index to sort by decreasing value
    batchs_idx = [order[i : i + batch_size] for i in range(0, len(texts), batch_size)]

    denses, sparses = [], []
    for batch_idx in batchs_idx:
        encoded = encode([texts[idx] for idx in batch_idx])
        denses.append(encoded.dense)
        sparses.append(encoded.sparse)

    inverse_order = np.argsort(order)

    merged_dense = np.vstack(denses)[inverse_order]
    merged_sparse = [j for i in sparses for j in i]
    final_sparse = [merged_sparse[idx] for idx in inverse_order]

    return Encoded(dense=merged_dense, sparse=final_sparse)


def load_bge_m3(
    model_name: str = "BAAI/bge-m3", device: str = "auto", max_length: int = 512
) -> EncodeFn:
    """Create an `EncodeFn` class from BGE-M3 (`FlagEmbedding.BGEM3FlagModel`)."""
    import FlagEmbedding
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    encoder = FlagEmbedding.BGEM3FlagModel(
        model_name,
        use_fp16=device == "cuda",
        normalize_embeddings=True,
        passage_max_length=max_length,
        devices=device,
    )

    def encode_fn(texte: list[str]) -> Encoded:
        encoded = encoder.encode(texte, return_sparse=True)
        sparses_vector = [to_sparse_vector(weight) for weight in encoded["lexical_weights"]]
        return Encoded(dense=encoded["dense_vecs"].astype(np.float32), sparse=sparses_vector)

    return encode_fn
