"""Build the search indexes with Qdrant and BM25"""

import json
import uuid
from collections.abc import Sequence
from pathlib import Path

import bm25s
from bm25s.tokenization import Tokenized
from qdrant_client import QdrantClient, models
from Stemmer import Stemmer

from philodebat.models.passage import Passage
from philodebat.retrieval.embed import Encoded

POINT_NAMESPACE = uuid.UUID("6f1c2a52-6d1e-4b8e-9a43-2f0e8c1d5b77")

PAYLOAD_INDEXES = ("author", "work_slug", "doc_type", "target_author", "period")
PAYLOAD_FIELDS = (*PAYLOAD_INDEXES, "n_tokens")

DENSE = "dense"
SPARSE = "sparse"

stemmer = Stemmer("french")


def point_id(passage_id: str) -> str:
    """Create the Qdrant id of a passage id with UUID v5"""
    return str(uuid.uuid5(POINT_NAMESPACE, passage_id))


def create_collection(
    client: QdrantClient,
    name: str,
    dense_dim: int,
    *,
    hnsw_m: int = 16,
    ef_construct: int = 200,
    recreate: bool = False,
) -> None:
    """Create the collection `name` with two named vectors"""
    if client.collection_exists(name) and not recreate:
        raise ValueError(f"The collection {name} already exists")

    if client.collection_exists(name) and recreate:
        client.delete_collection(name)

    vectors_config = {
        DENSE: models.VectorParams(
            size=dense_dim,
            distance=models.Distance.COSINE,
            hnsw_config=models.HnswConfigDiff(m=hnsw_m, ef_construct=ef_construct),
        )
    }
    sparse_vectors_config = {
        SPARSE: models.SparseVectorParams(),
    }
    client.create_collection(
        name, vectors_config=vectors_config, sparse_vectors_config=sparse_vectors_config
    )
    for index in PAYLOAD_INDEXES:
        client.create_payload_index(name, index)


def to_points(passages: Sequence[Passage], encoded: Encoded) -> list[models.PointStruct]:
    """Build a point in Qdrant for each passage"""
    if not (len(passages) == len(encoded.dense) == len(encoded.sparse)):
        raise ValueError(
            "`passages`, `encoded.dense` and `encoded.sparse` should be the same length"
        )
    ids = [point_id(passage.id) for passage in passages]
    vectors = [
        {
            DENSE: dense.tolist(),
            SPARSE: models.SparseVector(indices=sparse.indices, values=sparse.values),
        }
        for dense, sparse in zip(encoded.dense, encoded.sparse, strict=True)
    ]
    payloads = [
        {**{name: getattr(passage, name) for name in PAYLOAD_FIELDS}, "passage_id": passage.id}
        for passage in passages
    ]
    return [
        models.PointStruct(id=pid, payload=payload, vector=vector)
        for pid, payload, vector in zip(ids, payloads, vectors, strict=True)
    ]


def upsert_passages(
    client: QdrantClient,
    name: str,
    passages: Sequence[Passage],
    encoded: Encoded,
    batch_size: int = 256,
) -> int:
    """Write (or replace) the passages' points in the collection, by batch of `batch_size`"""
    if batch_size < 1:
        raise ValueError("`batch_size` must be greater than 1")

    if not (len(passages) == len(encoded.dense) == len(encoded.sparse)):
        raise ValueError(
            "`passages`, `encoded.dense` and `encoded.sparse` should be the same length"
        )

    idx_batches = [(i, i + batch_size) for i in range(0, len(passages), batch_size)]

    n_updated = 0
    for start, end in idx_batches:
        passages_batch = passages[start:end]
        encoded_batch = Encoded(dense=encoded.dense[start:end], sparse=encoded.sparse[start:end])
        points = to_points(passages_batch, encoded_batch)
        client.upsert(name, points)
        n_updated += len(passages_batch)
    return n_updated


def _tokenize(texts: Sequence[str]) -> Tokenized:
    """Tokenize a text using always the same parameters (french stopwords and french stemmer)"""
    return bm25s.tokenize(texts, stopwords="fr", stemmer=stemmer)


def build_bm25(texts: Sequence[str], k1: float = 1.2, b: float = 0.75) -> bm25s.BM25:
    """Build the BM25 index on normalized texts"""
    tokens = _tokenize(texts)
    retriever = bm25s.BM25(k1, b)
    retriever.index(tokens)
    return retriever


def bm25_search(
    retriever: bm25s.BM25, passage_ids: Sequence[str], query: str, k: int
) -> list[tuple[str, float]]:
    """
    The `k` best passages for `query` with (id, score), decreasing score
    """
    if k > len(passage_ids):
        k = len(passage_ids)

    tokenized_query = _tokenize(query)

    if len(tokenized_query.vocab) == 0:
        return []

    best_k = retriever.retrieve(tokenized_query, k=k, sorted=True)
    best_k_filtered = [
        (doc, score)
        for (doc, score) in zip(best_k.documents[0], best_k.scores[0], strict=True)
        if score != 0
    ]
    return [(passage_ids[doc], float(score)) for doc, score in best_k_filtered]


def save_bm25(retriever: bm25s.BM25, passage_ids: Sequence[str], directory: Path) -> None:
    """Save the BM25 index and the list of ids in `directory`"""
    directory.mkdir(parents=True, exist_ok=True)

    retriever.save(directory)
    with open(directory / "passage_ids.json", "w", encoding="utf-8") as file:
        json.dump(passage_ids, file, indent=2)


def load_bm25(directory: Path) -> tuple[bm25s.BM25, list[str]]:
    """Load the index of `save_bm25` and the list of ids"""
    index = bm25s.BM25.load(directory)
    with open(directory / "passage_ids.json", encoding="utf-8") as file:
        passage_ids = json.load(file)
    return index, passage_ids
