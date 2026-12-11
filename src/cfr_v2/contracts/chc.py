"""Help-center articles for the CHC store (LDR-0050): redacted articles and the snapshots that list them.

They mirror the procedure contracts where the shapes agree, but an article has no pages, review dates
or procedure key: it has a URL and a category, and is known across snapshots by its ``key``, the URL
(else its file's path under the folder).
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from ._base import SHA256_PATTERN, Contract
from .artifacts import ArtifactRef


class ChcSection(Contract):
    """Redacted text of one section, or one part of a long section."""

    index: int = Field(ge=0)
    title: str
    part: int = Field(default=1, ge=1)
    text: str = Field(min_length=1)
    pii_masked: int = Field(default=0, ge=0)


class ChcArticle(Contract):
    key: str = Field(min_length=1)  # the URL, else the path
    url: str | None = None
    path: str = Field(min_length=1)  # under the folder it was read from (an upload: its file name)
    title: str = Field(min_length=1)  # redacted
    category: str | None = None
    source_sha256: str = Field(pattern=SHA256_PATTERN)  # of the JSON file's bytes
    reader_version: str
    redaction_version: str
    sections: tuple[ChcSection, ...] = Field(min_length=1)


class ChcSnapshotEntry(Contract):
    key: str = Field(min_length=1)
    path: str = Field(min_length=1)
    source_sha256: str = Field(pattern=SHA256_PATTERN)
    source_ref: ArtifactRef  # the original JSON, RESTRICTED
    article_ref: ArtifactRef  # the ChcArticle, INTERNAL


class ChcFailure(Contract):
    path: str
    error: str  # a fixed word or the exception type: never the article's text


class ChcSnapshot(Contract):
    """What was read from one folder (or a snapshot plus added files). No timestamp, so the same input
    gives the same ref. ``kind`` tells it from a procedure snapshot."""

    kind: Literal["chc"] = "chc"
    source: str
    entries: tuple[ChcSnapshotEntry, ...]
    failures: tuple[ChcFailure, ...] = ()
    repeated: tuple[str, ...] = ()  # paths left out because an earlier file had the same key

    @model_validator(mode="after")
    def _keys_unique(self) -> ChcSnapshot:
        keys = [e.key for e in self.entries]
        if len(keys) != len(set(keys)):
            raise ValueError("an article's key is listed once")
        return self
