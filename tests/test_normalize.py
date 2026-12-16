"""Texte normalisé pour l'index lexical. Voir docs/specs/ingestion.md."""

import pytest

normalize = pytest.importorskip("philodebat.ingestion.normalize")

pytestmark = pytest.mark.todo


class TestNormalizeForIndex:
    """Texte normalisé pour BM25."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("La Loi Morale", "la loi morale"),
            ("il estoit", "il était"),
            ("Il Estoit", "il était"),
            ("les loix", "les lois"),
            ("le cœur et l’æther", "le coeur et l aether"),
            ("l'homme", "l homme"),
            ("il doit, il croit, soit", "il doit, il croit, soit"),  # pas de règle -oit -> -ait
            ("les rois et les lois", "les rois et les lois"),
            ("volonté  libre", "volonté libre"),  # accents conservés, blancs réduits
        ],
    )
    def test_normalizes(self, raw: str, expected: str) -> None:
        assert normalize.normalize_for_index(raw) == expected
