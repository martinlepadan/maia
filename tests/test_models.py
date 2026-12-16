"""Les modèles pydantic doivent rester alignés sur schemas/ (les schémas font foi)."""

import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from pydantic import BaseModel

from philodebat.models import Passage, Profile, Sources, Turn

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / "schemas"

CASES: list[tuple[str, type[BaseModel], Path]] = [
    ("passage", Passage, SCHEMAS / "examples" / "passage.example.json"),
    ("turn", Turn, SCHEMAS / "examples" / "turn.example.json"),
    ("profile", Profile, SCHEMAS / "examples" / "profile.example.json"),
    ("sources", Sources, SCHEMAS / "examples" / "sources.example.json"),
]


def load_schema(name: str) -> dict[str, Any]:
    schema: dict[str, Any] = json.loads((SCHEMAS / f"{name}.schema.json").read_text())
    return schema


def load_doc(path: Path) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(path.read_text())
    return doc


@pytest.mark.parametrize("name", ["passage", "turn", "profile", "sources"])
def test_schema_is_valid(name: str) -> None:
    Draft202012Validator.check_schema(load_schema(name))


@pytest.mark.parametrize(("name", "model", "path"), CASES)
def test_example_validates_against_schema_and_model(
    name: str, model: type[BaseModel], path: Path
) -> None:
    doc = load_doc(path)
    Draft202012Validator(load_schema(name)).validate(doc)
    model.model_validate(doc)


@pytest.mark.parametrize(("name", "model"), [(n, m) for n, m, _ in CASES])
def test_model_fields_match_schema(name: str, model: type[BaseModel]) -> None:
    schema = load_schema(name)
    json_names = {f.alias or k: f for k, f in model.model_fields.items()}
    assert set(json_names) == set(schema["properties"])
    required_in_model = {k for k, f in json_names.items() if f.is_required()}
    assert required_in_model <= set(schema["required"])


@pytest.mark.parametrize(("model", "path"), [(m, p) for _, m, p in CASES])
def test_round_trip_is_lossless(model: type[BaseModel], path: Path) -> None:
    doc = load_doc(path)
    dumped = json.loads(model.model_validate(doc).model_dump_json(exclude_unset=True))
    assert dumped == doc


def test_model_rejects_unknown_field() -> None:
    doc = load_doc(SCHEMAS / "examples" / "turn.example.json")
    doc["unexpected"] = 1
    with pytest.raises(ValueError):
        Turn.model_validate(doc)
