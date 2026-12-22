"""Encodage dense et sparse des passages. Voir docs/RAG.md et le cours 3."""

import numpy as np
import pytest

from philodebat.retrieval.embed import (
    Encoded,
    SparseVector,
    cosine_scores,
    encode_in_batches,
    l2_normalize,
    load_bge_m3,
    sparse_dot,
    to_sparse_vector,
)

pytestmark = pytest.mark.todo


class FakeEncoder:
    """Faux encodeur : un vecteur dense et un vecteur sparse calculés à partir du texte.

    Il garde la trace des lots reçus, pour vérifier le découpage.
    """

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def __call__(self, texts: list[str]) -> Encoded:
        self.batches.append(list(texts))
        dense = np.array([[len(t), t.count("e"), 1.0] for t in texts], dtype=np.float32)
        sparse = [SparseVector(indices=[len(t)], values=[1.0]) for t in texts]
        return Encoded(dense=dense, sparse=sparse)


class TestL2Normalize:
    """Normalisation des lignes à la norme 1."""

    def test_rows_have_unit_norm(self) -> None:
        x = np.array([[3.0, 4.0], [1.0, 1.0], [0.0, 2.0]], dtype=np.float32)
        norms = np.linalg.norm(l2_normalize(x), axis=1)
        np.testing.assert_allclose(norms, [1.0, 1.0, 1.0], rtol=1e-6)

    def test_keeps_direction(self) -> None:
        x = np.array([[3.0, 4.0]], dtype=np.float32)
        np.testing.assert_allclose(l2_normalize(x), [[0.6, 0.8]], rtol=1e-6)

    def test_zero_row_stays_zero(self) -> None:
        x = np.array([[0.0, 0.0], [2.0, 0.0]], dtype=np.float32)
        out = l2_normalize(x)
        assert not np.isnan(out).any()
        np.testing.assert_allclose(out, [[0.0, 0.0], [1.0, 0.0]])

    def test_returns_float32_and_leaves_input_unchanged(self) -> None:
        x = np.array([[3.0, 4.0]], dtype=np.float32)
        out = l2_normalize(x)
        assert out.dtype == np.float32
        np.testing.assert_array_equal(x, [[3.0, 4.0]])


class TestCosineScores:
    """Matrice des similarités cosinus entre requêtes et documents."""

    def test_shape_is_queries_by_docs(self) -> None:
        queries = np.ones((2, 3), dtype=np.float32)
        docs = np.ones((5, 3), dtype=np.float32)
        assert cosine_scores(queries, docs).shape == (2, 5)

    def test_known_angles(self) -> None:
        queries = np.array([[1.0, 0.0]], dtype=np.float32)
        docs = np.array([[2.0, 0.0], [0.0, 3.0], [-1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        np.testing.assert_allclose(
            cosine_scores(queries, docs), [[1.0, 0.0, -1.0, np.sqrt(0.5)]], atol=1e-6
        )

    def test_is_scale_invariant(self) -> None:
        queries = np.array([[1.0, 2.0]], dtype=np.float32)
        docs = np.array([[2.0, 1.0]], dtype=np.float32)
        np.testing.assert_allclose(
            cosine_scores(queries, docs), cosine_scores(10 * queries, 0.1 * docs), rtol=1e-5
        )


class TestToSparseVector:
    """Conversion des poids lexicaux de BGE-M3 (dictionnaire) en vecteur sparse."""

    def test_sorts_indices_and_converts_keys(self) -> None:
        sparse = to_sparse_vector({"12": 0.3, "5": 0.2})
        assert sparse == SparseVector(indices=[5, 12], values=[0.2, 0.3])

    def test_accepts_int_keys(self) -> None:
        assert to_sparse_vector({7: 0.5}) == SparseVector(indices=[7], values=[0.5])

    def test_drops_null_weights(self) -> None:
        assert to_sparse_vector({"1": 0.0, "2": 0.4}) == SparseVector(indices=[2], values=[0.4])

    def test_empty(self) -> None:
        assert to_sparse_vector({}) == SparseVector(indices=[], values=[])


class TestSparseDot:
    """Produit scalaire de deux vecteurs sparse (score lexical)."""

    def test_sums_products_of_shared_indices(self) -> None:
        a = SparseVector(indices=[1, 4, 9], values=[0.5, 0.2, 0.1])
        b = SparseVector(indices=[4, 9, 12], values=[0.3, 1.0, 0.7])
        assert sparse_dot(a, b) == pytest.approx(0.2 * 0.3 + 0.1 * 1.0)

    def test_no_shared_index_gives_zero(self) -> None:
        a = SparseVector(indices=[1], values=[0.5])
        b = SparseVector(indices=[2], values=[0.5])
        assert sparse_dot(a, b) == 0.0

    def test_is_symmetric(self) -> None:
        a = SparseVector(indices=[1, 3], values=[0.5, 0.25])
        b = SparseVector(indices=[3, 5], values=[0.8, 0.1])
        assert sparse_dot(a, b) == pytest.approx(sparse_dot(b, a))


BATCH_TEXTS = ["court", "un texte nettement plus long que les autres", "moyen texte", "ab", "ceci"]


class TestEncodeInBatches:
    """Encodage par lots, triés par longueur, dans l'ordre d'origine."""

    def test_output_is_in_input_order(self) -> None:
        encoder = FakeEncoder()
        out = encode_in_batches(BATCH_TEXTS, encoder, batch_size=2)
        expected = FakeEncoder()(BATCH_TEXTS)
        np.testing.assert_array_equal(out.dense, expected.dense)
        assert out.sparse == expected.sparse

    def test_batches_respect_batch_size(self) -> None:
        encoder = FakeEncoder()
        encode_in_batches(BATCH_TEXTS, encoder, batch_size=2)
        assert [len(b) for b in encoder.batches] == [2, 2, 1]

    def test_batches_are_sorted_by_decreasing_length(self) -> None:
        encoder = FakeEncoder()
        encode_in_batches(BATCH_TEXTS, encoder, batch_size=2)
        lengths = [len(t) for batch in encoder.batches for t in batch]
        assert lengths == sorted(lengths, reverse=True)

    def test_empty_input_calls_nothing(self) -> None:
        encoder = FakeEncoder()
        out = encode_in_batches([], encoder, batch_size=2)
        assert encoder.batches == []
        assert out.dense.shape[0] == 0
        assert out.sparse == []

    def test_rejects_non_positive_batch_size(self) -> None:
        with pytest.raises(ValueError):
            encode_in_batches(BATCH_TEXTS, FakeEncoder(), batch_size=0)


@pytest.mark.model
class TestLoadBgeM3:
    """Le vrai modèle (télécharge environ 2,3 Go au premier lancement)."""

    def test_dense_and_sparse(self) -> None:
        encode = load_bge_m3("BAAI/bge-m3", device="cpu")
        out = encode(
            [
                "Le devoir est la nécessité d'accomplir une action par respect pour la loi.",
                "Qu'est-ce que le devoir ?",
                "Le plaisir est le commencement et la fin de la vie heureuse.",
            ]
        )
        assert out.dense.shape == (3, 1024)
        np.testing.assert_allclose(np.linalg.norm(out.dense, axis=1), 1.0, rtol=1e-4)
        assert all(s.indices for s in out.sparse)
        scores = cosine_scores(out.dense[1:2], out.dense[[0, 2]])
        assert scores[0, 0] > scores[0, 1]  # la question sur le devoir est plus proche de Kant
        assert sparse_dot(out.sparse[1], out.sparse[0]) > sparse_dot(out.sparse[1], out.sparse[2])
