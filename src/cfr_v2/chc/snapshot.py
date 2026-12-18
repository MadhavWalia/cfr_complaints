"""Turning a folder of articles into a CHC snapshot (LDR-0050), as procedure snapshots are made.

Each article's original JSON is stored RESTRICTED; only its redacted form (a ``ChcArticle``) is
stored INTERNAL, and only that goes on to a store. An article that can't be read or redacted, or has
no text, is reported and left out. Entries are keyed by the article's URL (else its path): a second
file with a key already taken is left out and named in ``repeated``.

With ``previous``, an unchanged file (same bytes, same path, same reader and masker) is not redacted
again. With ``base``, the snapshot is ``base``'s articles (``leave_out`` drops some, by key or path)
plus the files given: a file whose key ``base`` has replaces that article (changed), one with the
same bytes is already in.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from cfr_v2.artifacts import StoredArtifact
from cfr_v2.contracts import (
    AuthorizationContext,
    ChcArticle,
    ChcFailure,
    ChcSection,
    ChcSnapshot,
    ChcSnapshotEntry,
    Classification,
    canonical_json,
)
from cfr_v2.redaction import Masker, RedactionRejectedError

from .articles import READER_VERSION, NotAnArticleError, article_files, parse_article
from .redact import redact_article, redaction_version

_READER = AuthorizationContext(principal="chc.snapshot", purpose="reuse earlier articles")


class FolderArticles:
    """Every article JSON under a folder, category subfolders included."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.name = f"folder:{folder.name}"

    def paths(self) -> list[str]:
        return [p.relative_to(self.folder).as_posix() for p in article_files(self.folder)]

    def read(self, path: str) -> bytes:
        return (self.folder / path).read_bytes()


class GivenArticles:
    """Files given one by one (an upload, or paths on the command line), known by their file names."""

    def __init__(self, files: dict[str, bytes], name: str = "given") -> None:
        self.files = files
        self.name = name

    def paths(self) -> list[str]:
        return sorted(self.files)

    def read(self, path: str) -> bytes:
        return self.files[path]


@dataclass
class ChcAdded:
    added: list[str] = field(default_factory=list)  # keys new to the snapshot
    changed: list[str] = field(default_factory=list)  # keys whose article was replaced
    already_in: list[str] = field(default_factory=list)  # paths of files the snapshot already has
    left_out: list[str] = field(default_factory=list)  # keys


@dataclass
class ChcSnapshotResult:
    ref: str
    snapshot: ChcSnapshot
    articles: dict[str, ChcArticle]  # by key
    stored: list[StoredArtifact] = field(default_factory=list)  # to register
    reused: int = 0  # articles taken from the previous or base snapshot unchanged
    added: ChcAdded | None = None


def load_chc_snapshot(store, ref: str) -> ChcSnapshot:
    return ChcSnapshot.model_validate_json(
        store.get(ref, classification=Classification.INTERNAL, authorization=_READER)
    )


def load_article(store, ref: str) -> ChcArticle:
    return ChcArticle.model_validate_json(store.get(ref, classification=Classification.INTERNAL, authorization=_READER))


def _matches(entry: ChcSnapshotEntry, wanted: str) -> bool:
    folded = wanted.strip().casefold()
    return folded in (entry.key.casefold(), entry.path.casefold())


def leave_out_unmatched(base: ChcSnapshot, leave_out: Sequence[str]) -> list[str]:
    """The names to leave out that match no article of ``base``: checked before anything is read."""
    return [w for w in leave_out if w.strip() and not any(_matches(e, w) for e in base.entries)]


def chc_article(article, sections, version: str) -> ChcArticle:
    return ChcArticle(
        key=article.key,
        url=article.url,
        path=article.path,
        title=article.title,
        category=article.category,
        source_sha256=article.source_sha256,
        reader_version=READER_VERSION,
        redaction_version=version,
        sections=tuple(
            ChcSection(index=s.section.index, title=s.section.title, part=s.section.part, text=s.section.text,
                       pii_masked=s.pii_masked)
            for s in sections
        ),
    )  # fmt: skip


def _reusable(
    store, previous: ChcSnapshot | None, version: str
) -> dict[tuple[str, str], tuple[ChcSnapshotEntry, ChcArticle]]:
    """Earlier articles by (bytes, path): a new reader or masker means reading them again."""
    found = {}
    for entry in previous.entries if previous else ():
        article = load_article(store, entry.article_ref)
        if article.reader_version == READER_VERSION and article.redaction_version == version:
            found[(entry.source_sha256, entry.path)] = (entry, article)
    return found


def build_chc_snapshot(  # noqa: C901
    source,
    *,
    store,
    masker: Masker,
    previous: ChcSnapshot | None = None,
    base: ChcSnapshot | None = None,
    leave_out: Sequence[str] = (),
    progress: Callable[[int, int, str], None] | None = None,
) -> ChcSnapshotResult:
    version = redaction_version(masker)
    entries: dict[str, ChcSnapshotEntry] = {}
    articles: dict[str, ChcArticle] = {}
    failures: list[ChcFailure] = []
    repeated: list[str] = []
    stored: list[StoredArtifact] = []
    reused = 0
    added = ChcAdded() if base is not None else None
    in_base: dict[str, str] = {}  # key -> sha256
    if base is not None:
        if unmatched := leave_out_unmatched(base, leave_out):
            raise ValueError(f"nothing in the snapshot to leave out as: {', '.join(unmatched)}")
        for entry in base.entries:
            if any(_matches(entry, w) for w in leave_out if w.strip()):
                added.left_out.append(entry.key)
                continue
            entries[entry.key] = entry
            articles[entry.key] = load_article(store, entry.article_ref)
            in_base[entry.key] = entry.source_sha256
            reused += 1
    base_hashes = set(in_base.values())
    reusable = _reusable(store, previous, version)
    seen: set[str] = set()  # keys the source gave
    paths = source.paths()
    for number, path in enumerate(paths, start=1):
        if progress:
            progress(number, len(paths), path)
        try:
            raw = source.read(path)
            sha256 = hashlib.sha256(raw).hexdigest()
            if sha256 in base_hashes:
                added.already_in.append(path)
                continue
            if (sha256, path) in reusable:
                entry, article = reusable[(sha256, path)]
                if article.key in seen:
                    repeated.append(path)
                    continue
                seen.add(article.key)
                entries[article.key], articles[article.key] = entry, article
                reused += 1
                continue
            parsed = parse_article(raw, path)
            if parsed.key in seen:
                repeated.append(path)
                continue
            seen.add(parsed.key)
            if not parsed.sections:
                failures.append(ChcFailure(path=path, error="NO_TEXT"))
                continue
            redacted = redact_article(parsed, masker)
            article = chc_article(redacted.article, redacted.sections, version)
            original = store.put(raw, media_type="application/json", classification=Classification.RESTRICTED)
            prepared = store.put(
                canonical_json(article), media_type="application/json", classification=Classification.INTERNAL
            )
        except NotAnArticleError:
            failures.append(ChcFailure(path=path, error="NOT_AN_ARTICLE"))
            continue
        except RedactionRejectedError as exc:  # a fixed reason, never text
            failures.append(ChcFailure(path=path, error=str(exc)))
            continue
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the rest; the type carries no content
            failures.append(ChcFailure(path=path, error=type(exc).__name__))
            continue
        stored += [original, prepared]
        if added is not None:
            (added.changed if article.key in in_base else added.added).append(article.key)
        entries[article.key] = ChcSnapshotEntry(
            key=article.key,
            path=path,
            source_sha256=sha256,
            source_ref=original.metadata.ref,
            article_ref=prepared.metadata.ref,
        )
        articles[article.key] = article
    if added is not None:
        reused -= len(added.changed)
        for names in (added.added, added.changed, added.already_in, added.left_out):
            names.sort()
    name = source.name if base is None else base.source.removesuffix("+added") + "+added"
    snapshot = ChcSnapshot(
        source=name,
        entries=tuple(entries[k] for k in sorted(entries)),
        failures=tuple(failures),
        repeated=tuple(sorted(repeated)),
    )
    saved = store.put(canonical_json(snapshot), media_type="application/json", classification=Classification.INTERNAL)
    return ChcSnapshotResult(saved.metadata.ref, snapshot, articles, [*stored, saved], reused, added)
