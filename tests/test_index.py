"""Index Qdrant (dense + sparse) et BM25."""

import json
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from philodebat.models.passage import Passage
from philodebat.retrieval.embed import Encoded, SparseVector
from philodebat.retrieval.index import (
    DENSE,
    PAYLOAD_INDEXES,
    POINT_NAMESPACE,
    SPARSE,
    bm25_search,
    build_bm25,
    create_collection,
    load_bm25,
    point_id,
    save_bm25,
    to_points,
    upsert_passages,
)

EXAMPLE = json.loads(
    (Path(__file__).parents[1] / "schemas" / "examples" / "passage.example.json").read_text()
)

# Trois passages fictifs : textes normalisés en minuscules, comme les produit normalize.py.
TEXTS = {
    "kant.groundwork.s1.001": (
        "kant",
        "le devoir est la nécessité d'accomplir une action par respect pour la loi morale.",
    ),
    "kant.groundwork.s2.004": (
        "kant",
        "agis uniquement d'après la maxime qui peut devenir une loi universelle.",
    ),
    "epicurus.letter_menoeceus.s1.002": (
        "epicurus",
        "le plaisir est le commencement et la fin de la vie bienheureuse.",
    ),
}


def make_passage(passage_id: str, author: str, text: str) -> Passage:
    doc: dict[str, Any] = {
        **EXAMPLE,
        "id": passage_id,
        "author": author,
        "work_slug": passage_id.split(".")[1],
        "text": text,
        "text_normalized": text,
        "sentences": [[0, len(text)]],
    }
    return Passage.model_validate(doc)


PASSAGES = [make_passage(pid, author, text) for pid, (author, text) in TEXTS.items()]

# Vecteurs choisis à la main : chaque passage pointe dans sa propre direction.
ENCODED = Encoded(
    dense=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32),
    sparse=[
        SparseVector(indices=[10, 20], values=[0.5, 0.3]),
        SparseVector(indices=[20, 30], values=[0.4, 0.2]),
        SparseVector(indices=[40], values=[0.9]),
    ],
)


@pytest.fixture
def client() -> QdrantClient:
    return QdrantClient(":memory:")


class TestPointId:
    """Identifiant Qdrant dérivé de l'identifiant de passage."""

    def test_is_a_stable_uuid5(self) -> None:
        pid = "kant.groundwork.s1.001"
        assert point_id(pid) == str(uuid.uuid5(POINT_NAMESPACE, pid))
        assert point_id(pid) == point_id(pid)

    def test_distinct_passages_get_distinct_ids(self) -> None:
        assert len({point_id(pid) for pid in TEXTS}) == len(TEXTS)


class TestCreateCollection:
    """Collection à deux vecteurs nommés : dense (cosinus) et sparse."""

    def test_named_vectors(self, client: QdrantClient) -> None:
        create_collection(client, "philo", dense_dim=3)
        params = client.get_collection("philo").config.params
        assert isinstance(params.vectors, dict)
        assert params.vectors[DENSE].size == 3
        assert params.vectors[DENSE].distance == models.Distance.COSINE
        assert params.sparse_vectors is not None and SPARSE in params.sparse_vectors

    def test_existing_collection_without_recreate_raises(self, client: QdrantClient) -> None:
        create_collection(client, "philo", dense_dim=3)
        with pytest.raises(ValueError):
            create_collection(client, "philo", dense_dim=3)

    def test_recreate_empties_the_collection(self, client: QdrantClient) -> None:
        create_collection(client, "philo", dense_dim=3)
        upsert_passages(client, "philo", PASSAGES, ENCODED)
        create_collection(client, "philo", dense_dim=3, recreate=True)
        assert client.count("philo").count == 0

    def test_recreated_collection_is_usable(self, client: QdrantClient) -> None:
        create_collection(client, "philo", dense_dim=3)
        create_collection(client, "philo", dense_dim=3, recreate=True)
        assert upsert_passages(client, "philo", PASSAGES, ENCODED) == 3
        hits = client.query_points("philo", query=[0.0, 1.0, 0.0], using=DENSE, limit=1).points
        assert hits[0].id == point_id("kant.groundwork.s2.004")

    def test_recreate_without_existing_collection(self, client: QdrantClient) -> None:
        create_collection(client, "philo", dense_dim=3, recreate=True)
        assert client.collection_exists("philo")

    def test_payload_indexes_are_requested(self) -> None:
        # Le mode local ignore ces index : on observe donc les appels, avec un faux client.
        fake = MagicMock(spec=QdrantClient)
        fake.collection_exists.return_value = False
        create_collection(fake, "philo", dense_dim=3)
        calls = [str(call) for call in fake.create_payload_index.call_args_list]
        assert len(calls) == len(PAYLOAD_INDEXES)
        for field in PAYLOAD_INDEXES:
            assert any(repr(field) in call for call in calls), field


class TestToPoints:
    """Un point Qdrant par passage."""

    def test_ids_vectors_and_payload(self) -> None:
        points = to_points(PASSAGES, ENCODED)
        assert [p.id for p in points] == [point_id(p.id) for p in PASSAGES]
        first = points[0]
        assert isinstance(first.vector, dict)
        assert first.vector[DENSE] == [1.0, 0.0, 0.0]
        assert first.vector[SPARSE] == models.SparseVector(indices=[10, 20], values=[0.5, 0.3])
        assert first.payload is not None
        assert first.payload["passage_id"] == "kant.groundwork.s1.001"
        assert first.payload["author"] == "kant"
        assert first.payload["work_slug"] == "groundwork"
        assert first.payload["doc_type"] == "primary"
        assert first.payload["n_tokens"] == PASSAGES[0].n_tokens
        assert {"target_author", "period"} <= first.payload.keys()

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError):
            to_points(PASSAGES[:2], ENCODED)


class TestUpsertPassages:
    """Écriture dans Qdrant, puis recherche dense, sparse et filtrée."""

    @pytest.fixture
    def filled(self, client: QdrantClient) -> QdrantClient:
        create_collection(client, "philo", dense_dim=3)
        assert upsert_passages(client, "philo", PASSAGES, ENCODED, batch_size=2) == 3
        return client

    def test_count(self, filled: QdrantClient) -> None:
        assert filled.count("philo").count == 3

    def test_upsert_twice_does_not_duplicate(self, filled: QdrantClient) -> None:
        upsert_passages(filled, "philo", PASSAGES, ENCODED)
        assert filled.count("philo").count == 3

    def test_length_mismatch_writes_nothing(self, client: QdrantClient) -> None:
        # Deux passages et trois vecteurs : un découpage par lots de 2 masque l'écart.
        create_collection(client, "philo", dense_dim=3)
        with pytest.raises(ValueError):
            upsert_passages(client, "philo", PASSAGES[:2], ENCODED, batch_size=2)
        assert client.count("philo").count == 0

    @pytest.mark.parametrize("batch_size", [0, -1])
    def test_invalid_batch_size_raises(self, client: QdrantClient, batch_size: int) -> None:
        create_collection(client, "philo", dense_dim=3)
        with pytest.raises(ValueError):
            upsert_passages(client, "philo", PASSAGES, ENCODED, batch_size=batch_size)

    def test_dense_search(self, filled: QdrantClient) -> None:
        hits = filled.query_points("philo", query=[0.1, 0.9, 0.0], using=DENSE, limit=1).points
        assert hits[0].payload is not None
        assert hits[0].payload["passage_id"] == "kant.groundwork.s2.004"

    def test_sparse_search(self, filled: QdrantClient) -> None:
        query = models.SparseVector(indices=[40], values=[1.0])
        hits = filled.query_points("philo", query=query, using=SPARSE, limit=1).points
        assert hits[0].payload is not None
        assert hits[0].payload["passage_id"] == "epicurus.letter_menoeceus.s1.002"

    def test_filter_by_author(self, filled: QdrantClient) -> None:
        only_kant = models.Filter(
            must=[models.FieldCondition(key="author", match=models.MatchValue(value="kant"))]
        )
        hits = filled.query_points(
            "philo", query=[0.0, 0.0, 1.0], using=DENSE, query_filter=only_kant, limit=3
        ).points
        assert {h.payload["author"] for h in hits if h.payload} == {"kant"}


BM25_IDS = list(TEXTS)
BM25_CORPUS = [text for _, text in TEXTS.values()]


class TestBm25:
    """Index BM25 sur le texte normalisé : racinisation et mots vides français."""

    def test_best_match_first(self) -> None:
        retriever = build_bm25(BM25_CORPUS)
        hits = bm25_search(retriever, BM25_IDS, "respect de la loi morale", k=3)
        assert hits[0][0] == "kant.groundwork.s1.001"
        assert all(score > 0 for _, score in hits)

    def test_stemming_matches_inflected_forms(self) -> None:
        retriever = build_bm25(BM25_CORPUS)
        hits = bm25_search(retriever, BM25_IDS, "les devoirs", k=1)
        assert hits[0][0] == "kant.groundwork.s1.001"

    def test_stopwords_only_query_returns_nothing(self) -> None:
        retriever = build_bm25(BM25_CORPUS)
        assert bm25_search(retriever, BM25_IDS, "le la les de", k=3) == []

    def test_k_larger_than_corpus(self) -> None:
        retriever = build_bm25(BM25_CORPUS)
        assert len(bm25_search(retriever, BM25_IDS, "loi", k=50)) <= 3

    def test_save_and_load_round_trip(self, tmp_path: Path) -> None:
        retriever = build_bm25(BM25_CORPUS)
        save_bm25(retriever, BM25_IDS, tmp_path / "kant")
        loaded, ids = load_bm25(tmp_path / "kant")
        assert ids == BM25_IDS
        query = "maxime universelle"
        assert bm25_search(loaded, ids, query, k=2) == bm25_search(retriever, BM25_IDS, query, k=2)
