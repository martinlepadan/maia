"""Profil doctrinal. Référence : schemas/profile.schema.json."""

import datetime
from typing import Annotated, Literal

from pydantic import Field

from philodebat.models._base import StrictModel

YearSpan = tuple[int, int]


class Card(StrictModel):
    tagline: Annotated[str, Field(max_length=160)]
    summary: Annotated[str, Field(max_length=600)]
    strong_topics: Annotated[list[str], Field(min_length=1)]
    weak_topics: list[str]
    key_concepts: Annotated[list[str], Field(max_length=3)]


class Concept(StrictModel):
    term: str
    definition: Annotated[str, Field(max_length=500)]
    common_synonyms: list[str]
    passages: list[str]


class Thesis(StrictModel):
    id: str
    statement: str
    period: str | None = None
    status: Literal["text", "reconstruction"]
    passages: list[str]


class KnownObjection(StrictModel):
    id: str
    author: str
    statement: str
    critique_passages: list[str] = Field(default_factory=list)
    reply: str
    reply_status: Literal["text", "reconstruction"]


class Voice(StrictModel):
    register_: Annotated[str, Field(alias="register")]


class Guardrails(StrictModel):
    avoid: list[str]


class Review(StrictModel):
    status: Literal["draft", "reviewed"]
    reviewer: str | None = None
    date: datetime.date | None = None
    notes: str | None = None


class Profile(StrictModel):
    slug: Annotated[str, Field(pattern=r"^[a-z0-9_]+$")]
    name: str
    dates: YearSpan
    periods: dict[str, YearSpan] | None = None
    card: Card
    concepts: Annotated[list[Concept], Field(min_length=3)]
    theses: Annotated[list[Thesis], Field(min_length=3)]
    argumentative_moves: list[str]
    known_objections: list[KnownObjection]
    voice: Voice
    guardrails: Guardrails
    review: Review
