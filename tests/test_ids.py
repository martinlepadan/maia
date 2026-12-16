"""Identifiants de passages et empreintes. Voir docs/specs/ingestion.md."""

import hashlib
import json
import re
from pathlib import Path

import pytest

ids = pytest.importorskip("philodebat.ingestion.ids")

pytestmark = pytest.mark.todo

SCHEMA = json.loads((Path(__file__).parents[1] / "schemas" / "passage.schema.json").read_text())
ID_PATTERN = re.compile(SCHEMA["properties"]["id"]["pattern"])


class TestSlugify:
    """Titres de section en identifiants."""

    @pytest.mark.parametrize(
        ("title", "expected"),
        [
            ("PREMIÈRE SECTION", "premiere_section"),
            ("Chapitre II. L’esprit libre", "chapitre_ii_l_esprit_libre"),
            ("  Œuvre — d'exemple !  ", "oeuvre_d_exemple"),
            ("24.", "24"),
        ],
    )
    def test_slugifies(self, title: str, expected: str) -> None:
        assert ids.slugify(title) == expected


class TestPassageId:
    """Format des identifiants de passages."""

    def test_format(self) -> None:
        pid = ids.passage_id("kant", "groundwork", ["s2"], 17)
        assert pid == "kant.groundwork.s2.017"
        assert ID_PATTERN.fullmatch(pid)

    def test_with_nested_sections(self) -> None:
        pid = ids.passage_id("nietzsche", "beyond_good_evil", ["ch2", "a24"], 1)
        assert pid == "nietzsche.beyond_good_evil.ch2.a24.001"
        assert ID_PATTERN.fullmatch(pid)


class TestTextHash:
    """Empreinte du texte."""

    def test_is_sha256_of_utf8(self) -> None:
        text = "La loi morale."
        assert ids.text_hash(text) == hashlib.sha256(text.encode("utf-8")).hexdigest()
        assert ids.text_hash(text) == ids.text_hash("La loi morale.")
        assert ids.text_hash(text) != ids.text_hash("La loi morale !")
