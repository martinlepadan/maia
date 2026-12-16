"""Tour de parole d'un philosophe. Référence : schemas/turn.schema.json."""

from typing import Annotated, Literal

from pydantic import Field

from philodebat.models._base import StrictModel

Status = Literal["text", "reconstruction", "extrapolation"]
Relation = Literal["attacks", "supports", "refines"]


class Quote(StrictModel):
    passage_id: str
    sentences: tuple[Annotated[int, Field(ge=0)], Annotated[int, Field(ge=0)]]
    """Plage inclusive [s_start, s_end] d'indices de phrases du passage."""


class Claim(StrictModel):
    id: str
    text: Annotated[str, Field(min_length=1, max_length=600)]
    status: Status
    support: Annotated[list[str], Field(max_length=4)]
    quote: Quote | None


class Turn(StrictModel):
    speaker: Annotated[str, Field(pattern=r"^[a-z0-9_]+$")]
    replies_to: str | None
    relation: Relation | None
    claims: Annotated[list[Claim], Field(min_length=1, max_length=6)]
    concepts_used: list[str]
