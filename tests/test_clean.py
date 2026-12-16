"""Nettoyage du texte et du HTML de Wikisource. Voir docs/specs/ingestion.md."""

from pathlib import Path

import pytest

clean = pytest.importorskip("philodebat.ingestion.clean")

pytestmark = pytest.mark.todo

FIXTURE = Path(__file__).parent / "fixtures" / "wikisource" / "page_fictive.html"


class TestCleanText:
    """Nettoyage d'une chaîne."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("volonté", "volonté"),  # NFD -> NFC
            ("mo­ral", "moral"),  # trait d'union conditionnel
            ("mo-\nral", "moral"),  # césure de fin de ligne
            ("peut-être", "peut-être"),  # vrai trait d'union conservé
            ("dit : « Celui", "dit : « Celui"),  # insécables
            ("dit : oui", "dit : oui"),  # fine insécable
            ("l'homme", "l’homme"),  # apostrophe unifiée
            ("singulière  \n simplification", "singulière simplification"),
            ("  cœur et æther  ", "cœur et æther"),  # ligatures conservées, bords retirés
        ],
    )
    def test_cleans(self, raw: str, expected: str) -> None:
        assert clean.clean_text(raw) == expected

    def test_is_idempotent(self) -> None:
        once = clean.clean_text("Le devoir  d'agir,\nmo-\nral.")
        assert clean.clean_text(once) == once


class TestHtmlToBlocks:
    """Extraction des blocs et des notes d'une page HTML."""

    def test_keeps_only_text_blocks(self) -> None:
        page = clean.html_to_blocks(FIXTURE.read_text())
        assert [(b.tag, b.text) for b in page.blocks] == [
            ("div", "PREMIÈRE SECTION"),
            (
                "p",
                "La raison commune distingue le devoir de l’inclination. "
                "Elle le fait sans philosophie, par un sentiment de bons exemples.",
            ),
            (
                "p",
                "Le Maître dit : « Agir par devoir est autre chose "
                "qu’agir conformément au devoir. »",
            ),
            ("div", "24."),
            (
                "p",
                "Une maxime maxime n’a de valeur morale que si elle peut devenir "
                "une loi universelle.",
            ),
        ]

    def test_keeps_css_classes(self) -> None:
        page = clean.html_to_blocks(FIXTURE.read_text())
        marker = next(b for b in page.blocks if b.text == "24.")
        assert "center" in marker.classes

    def test_extracts_notes(self) -> None:
        page = clean.html_to_blocks(FIXTURE.read_text())
        assert len(page.notes) == 1
        note = page.notes[0]
        assert note.group == "Notes de l’auteur"
        assert note.label == "1"
        assert note.text == "* Note fictive de l’auteur sur l’inclination."

    def test_drops_header_footer_and_navigation(self) -> None:
        page = clean.html_to_blocks(FIXTURE.read_text())
        all_text = " ".join(b.text for b in page.blocks)
        for unwanted in ("Navigation", "Auteur Fictif", "Pied de page", "Page:", "[1]", "____"):
            assert unwanted not in all_text
