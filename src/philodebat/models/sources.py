"""Déclaration des sources d'un philosophe. Référence : schemas/sources.schema.json."""

from typing import Annotated, Literal

from pydantic import Field

from philodebat.models._base import StrictModel
from philodebat.models.passage import DocType, Slug

LicenseStatus = Literal["public_domain", "private_copyrighted", "TODO"]
Provider = Literal["wikisource", "gallica", "gutenberg", "epub", "local_file", "other"]


class Translator(StrictModel):
    name: str
    death_year: int | str
    """Entier, ou TODO si non vérifié."""
    translation_year: int | str


class License(StrictModel):
    status: LicenseStatus
    reuse_terms: str
    verified_on: str | None


class SourceEntry(StrictModel):
    id: Slug
    work: str
    work_slug: Slug
    work_date: int | None
    doc_type: DocType
    target_author: str | None = None
    period: str | None = None
    language: Annotated[str, Field(pattern=r"^[a-z]{2}$")]
    translator: Translator | None
    author_death_year: int | str | None = None
    provider: Provider
    url: str | None
    path: str | None = None
    license: License
    canonical_scheme: str | None
    notes: str | None = None

    @property
    def ingestible(self) -> bool:
        """Une source n'est ingérée que si sa licence a été vérifiée."""
        return self.license.status != "TODO"


class Sources(StrictModel):
    philosopher: Slug
    sources: list[SourceEntry]
