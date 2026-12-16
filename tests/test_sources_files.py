"""Chaque philosophers/<slug>/sources.yaml doit respecter le schéma et le modèle."""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from jsonschema import Draft202012Validator

from philodebat.models import Sources

ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = sorted(
    p for p in (ROOT / "philosophers").glob("*/sources.yaml") if p.parent.name != "_template"
)


@pytest.mark.parametrize("path", SOURCE_FILES, ids=lambda p: p.parent.name)
def test_sources_file_is_valid(path: Path) -> None:
    doc: dict[str, Any] = yaml.safe_load(path.read_text())
    schema = json.loads((ROOT / "schemas" / "sources.schema.json").read_text())
    Draft202012Validator(schema).validate(doc)
    sources = Sources.model_validate(doc)
    assert sources.philosopher == path.parent.name
    assert len({s.id for s in sources.sources}) == len(sources.sources)
