"""Passage du corpus. Référence : schemas/passage.schema.json."""

from typing import Annotated, Literal

from pydantic import Field

from philodebat.models._base import StrictModel

Slug = Annotated[str, Field(pattern=r"^[a-z0-9_]+$")]
DocType = Literal["primary", "critique", "context"]
SentenceSpan = tuple[Annotated[int, Field(ge=0)], Annotated[int, Field(ge=1)]]


class Passage(StrictModel):
    id: Annotated[str, Field(pattern=r"^[a-z0-9_]+(\.[a-z0-9_]+)+$")]
    author: Slug
    work: str
    work_slug: Slug
    work_date: int | None
    period: str | None = None
    translator: str | None
    section_path: list[str]
    canonical_ref: str | None
    doc_type: DocType
    target_author: str | None
    language: Annotated[str, Field(pattern=r"^[a-z]{2}$")]
    text: Annotated[str, Field(min_length=1)]
    text_normalized: str
    sentences: Annotated[list[SentenceSpan], Field(min_length=1)]
    n_tokens: Annotated[int, Field(ge=1)]
    parent_id: str | None
    source_id: str
    text_hash: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    pipeline_version: str
