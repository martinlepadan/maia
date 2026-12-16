"""Découpage des paragraphes en passages. Voir docs/specs/ingestion.md."""

import itertools
import re

import pytest

from philodebat.ingestion.segment import (
    Segment,
    load_offsetter,
    pack_sentences,
    segment_paragraph,
    sentence_token_counts,
)


def whitespace_offsetter(text: str) -> list[tuple[int, int]]:
    """Faux tokenizer : un token par mot (suite de caractères non blancs)."""
    return [m.span() for m in re.finditer(r"\S+", text)]


TEXT = "Le devoir. La loi morale."
SENTENCES = [(0, 10), (11, 25)]


class TestSentenceTokenCounts:
    """Comptage des tokens de chaque phrase."""

    def test_counts_tokens_per_sentence(self) -> None:
        offsets = whitespace_offsetter(TEXT)
        assert sentence_token_counts(TEXT, SENTENCES, offsets) == [2, 3]

    def test_ignores_special_tokens(self) -> None:
        offsets = [(0, 0), *whitespace_offsetter(TEXT), (0, 0)]
        assert sentence_token_counts(TEXT, SENTENCES, offsets) == [2, 3]

    @pytest.mark.parametrize(
        "offsets",
        [
            # BGE-M3 par la bibliothèque tokenizers : l'espace de tête est dans l'offset du token.
            [(0, 0), (0, 2), (2, 9), (9, 10), (10, 13), (13, 17), (17, 24), (24, 25), (0, 0)],
            # BGE-M3 par transformers (offsets rognés) : même comptage attendu.
            [(0, 0), (0, 2), (3, 9), (9, 10), (11, 13), (14, 17), (18, 24), (24, 25), (0, 0)],
        ],
    )
    def test_with_real_offsets(self, offsets: list[tuple[int, int]]) -> None:
        assert sentence_token_counts(TEXT, SENTENCES, offsets) == [3, 4]

    def test_token_across_two_sentences_counts_for_both(self) -> None:
        assert sentence_token_counts("ab. cd.", [(0, 3), (4, 7)], [(2, 5)]) == [1, 1]


class TestPackSentences:
    """Regroupement des phrases en paquets."""

    @pytest.mark.parametrize(
        ("counts", "max_tokens", "overlap", "expected"),
        [
            ([], 400, 1, []),
            ([100, 100, 100], 400, 1, [(0, 3)]),
            ([200, 150, 100, 50], 400, 1, [(0, 2), (1, 4)]),
            ([200, 150, 100, 50], 400, 0, [(0, 2), (2, 4)]),
            ([300, 300, 300], 400, 1, [(0, 1), (1, 2), (2, 3)]),
            # La phrase de recouvrement (50) plus la suivante (380) dépassent le budget :
            # pas de recouvrement, plutôt qu'un paquet qui n'apporterait rien de nouveau.
            ([300, 50, 380, 10], 400, 1, [(0, 2), (2, 4)]),
            # Une phrase trop longue forme un paquet à elle seule.
            ([100, 900, 100], 400, 1, [(0, 1), (1, 2), (2, 3)]),
            ([900], 400, 1, [(0, 1)]),
            # Recouvrement de deux phrases quand il tient.
            ([100, 100, 100, 100, 100], 300, 2, [(0, 3), (1, 4), (2, 5)]),
        ],
    )
    def test_expected_packs(
        self, counts: list[int], max_tokens: int, overlap: int, expected: list[tuple[int, int]]
    ) -> None:
        assert pack_sentences(counts, max_tokens, overlap) == expected

    @pytest.mark.parametrize(
        "counts",
        [[120, 80, 260, 40, 40, 300, 10, 390, 5, 5], [400, 1, 399, 2, 398], [50] * 30],
    )
    def test_invariants(self, counts: list[int]) -> None:
        packs = pack_sentences(counts, 400, overlap=1)
        assert packs[0][0] == 0 and packs[-1][1] == len(counts)
        for start, end in packs:
            assert start < end
            assert sum(counts[start:end]) <= 400 or end - start == 1
        for (s1, e1), (s2, e2) in itertools.pairwise(packs):
            assert s1 < s2 < e2 and e1 < e2  # avance toujours, et apporte une phrase nouvelle
            assert e1 - s2 <= 1  # recouvrement d'au plus une phrase
            assert s2 <= e1  # pas de trou


class TestSegmentParagraph:
    """Découpage d'un paragraphe en passages."""

    def test_short_paragraph_is_one_segment(self) -> None:
        segments = segment_paragraph(TEXT, SENTENCES, whitespace_offsetter, max_tokens=400)
        assert segments == [
            Segment(
                sentence_range=(0, 2),
                char_span=(0, 25),
                sentences=[(0, 10), (11, 25)],
                n_tokens=5,
                oversized=False,
            )
        ]

    def test_long_paragraph_rebases_sentences(self) -> None:
        text = "Un deux trois. Quatre cinq. Six sept huit neuf."
        sentences = [(0, 14), (15, 27), (28, 47)]
        segments = segment_paragraph(text, sentences, whitespace_offsetter, max_tokens=5, overlap=1)
        assert [s.sentence_range for s in segments] == [(0, 2), (2, 3)]
        second = segments[1]
        assert second.char_span == (28, 47)
        assert second.sentences == [(0, 19)]
        assert text[slice(*second.char_span)] == "Six sept huit neuf."
        assert second.n_tokens == 4
        assert [s.oversized for s in segments] == [False, False]

    def test_texts_are_substrings_of_paragraph(self) -> None:
        text = "Un deux trois. Quatre cinq. Six sept huit neuf."
        sentences = [(0, 14), (15, 27), (28, 47)]
        for seg in segment_paragraph(text, sentences, whitespace_offsetter, max_tokens=5):
            passage = text[slice(*seg.char_span)]
            for start, end in seg.sentences:
                assert passage[start:end] == text[seg.char_span[0] + start : seg.char_span[0] + end]

    def test_atomic_paragraph_is_never_split(self) -> None:
        text = "Un deux trois. Quatre cinq. Six sept huit neuf."
        sentences = [(0, 14), (15, 27), (28, 47)]
        segments = segment_paragraph(
            text, sentences, whitespace_offsetter, max_tokens=5, atomic=True
        )
        assert len(segments) == 1
        assert segments[0].sentence_range == (0, 3)
        assert segments[0].n_tokens == 9
        assert segments[0].oversized

    def test_atomic_paragraph_keeps_one_span_per_sentence(self) -> None:
        text = "Un deux trois. Quatre cinq. Six sept huit neuf."
        sentences = [(0, 14), (15, 27), (28, 47)]
        (segment,) = segment_paragraph(text, sentences, whitespace_offsetter, atomic=True)
        assert segment.char_span == (0, 47)
        assert segment.sentences == [(0, 14), (15, 27), (28, 47)]
        assert not segment.oversized  # 9 tokens, sous le budget par défaut de 400

    def test_oversized_sentence(self) -> None:
        text = "Court. " + " ".join(["mot"] * 10) + "."
        sentences = [(0, 6), (7, len(text))]
        segments = segment_paragraph(text, sentences, whitespace_offsetter, max_tokens=5)
        assert [s.sentence_range for s in segments] == [(0, 1), (1, 2)]
        assert [s.oversized for s in segments] == [False, True]

    def test_empty_paragraph(self) -> None:
        assert segment_paragraph("", [], whitespace_offsetter) == []


class TestLoadOffsetter:
    """Offsets du vrai tokenizer."""

    @pytest.mark.model
    def test_bge_m3(self) -> None:
        offsetter = load_offsetter("BAAI/bge-m3")
        # Mesuré le 2026-11-23 : sans tokens spéciaux, espaces de tête comprises.
        assert offsetter(TEXT) == [(0, 2), (2, 9), (9, 10), (10, 13), (13, 17), (17, 24), (24, 25)]
