"""Découpage en phrases. Voir docs/specs/ingestion.md."""

import itertools

import pytest

sentences = pytest.importorskip("philodebat.ingestion.sentences")

pytestmark = pytest.mark.todo


def split(text: str) -> list[str]:
    return [text[a:b] for a, b in sentences.split_sentences(text)]


class TestSplitSentences:
    """Découpage en phrases."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Le devoir. La loi morale.", ["Le devoir.", "La loi morale."]),
            (
                "Sommes-nous libres ? Oui ! Sans doute.",
                ["Sommes-nous libres ?", "Oui !", "Sans doute."],
            ),
            ("M. Kant écrit. Il a raison.", ["M. Kant écrit.", "Il a raison."]),
            (
                "Voir cf. p. 12 du livre. Puis la suite.",
                ["Voir cf. p. 12 du livre.", "Puis la suite."],
            ),
            ("J.-J. Rousseau le dit. Kant le lit.", ["J.-J. Rousseau le dit.", "Kant le lit."]),
            ("Il hésite… puis il part.", ["Il hésite… puis il part."]),
            ("Il hésite… Puis il part.", ["Il hésite…", "Puis il part."]),
            (
                "1. Le Maître dit : « Étudier est un plaisir. »",
                ["1. Le Maître dit : « Étudier est un plaisir. »"],
            ),
            (
                "Il dit : « Avoir des intentions droites. » Puis il partit.",
                ["Il dit : « Avoir des intentions droites. »", "Puis il partit."],
            ),
            ("Une seule phrase sans point final", ["Une seule phrase sans point final"]),
            ("", []),
        ],
    )
    def test_splits(self, text: str, expected: list[str]) -> None:
        assert split(text) == expected

    @pytest.mark.parametrize(
        "text",
        [
            "Le devoir. La loi morale.",
            "Sommes-nous libres ? Oui ! Sans doute. M. Kant le dit… puis se tait.",
            "1. Le Maître dit : « Si le prince conduit le peuple au moyen des lois, "
            "le peuple obéit. »",
        ],
    )
    def test_spans_cover_text_without_overlap(self, text: str) -> None:
        spans = sentences.split_sentences(text)
        covered = "".join(text[a:b] for a, b in spans)
        assert covered.replace(" ", "") == text.replace(" ", "")
        for a, b in spans:
            assert a < b
            assert not text[a].isspace() and not text[b - 1].isspace()
        for (_, e1), (s2, _) in itertools.pairwise(spans):
            assert e1 <= s2
