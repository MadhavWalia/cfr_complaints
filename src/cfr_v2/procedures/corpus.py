"""Turn a procedure source into a snapshot (LDR-0019): extract, redact, store, pick the current versions.

Originals are stored as RESTRICTED. Only redacted text is stored as INTERNAL, and only that goes on
to indexing. A document that can't be read or redacted is reported and left out, never stored unredacted.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date

from cfr_v2.artifacts import StoredArtifact
from cfr_v2.contracts import (
    AuthorizationContext,
    Classification,
    ExtractionQuality,
    ProcedureDocument,
    ProcedureFailure,
    ProcedureSection,
    ProcedureSnapshot,
    ProcedureSnapshotEntry,
    ProcedureStatus,
    VersionFlag,
    canonical_json,
    ref_from_sha256,
)
from cfr_v2.intake.redaction import REDACTION_VERSION, Masker, ProfanityFilter, redact

from .extract import EXTRACTOR_VERSION, ExtractedDocument, date_from_file_name, extract_pdf, procedure_key
from .sources import ProcedureSource, SourceDocument

_READER = AuthorizationContext(principal="procedures.snapshot", purpose="reuse earlier extraction")
_NO_WORDS = ProfanityFilter()  # reference documents: a word list would only remove terms they need


def redaction_version(masker: Masker) -> str:
    return f"{REDACTION_VERSION}+{masker.version}"


def name_from_file(file_name: str) -> str:
    """A document's name: its file name without the ``.pdf``. Not the name on its first page, which is
    read less reliably and differs from how the files are known."""
    stem = re.sub(r"\.pdf$", "", file_name.strip(), flags=re.IGNORECASE).strip()
    return stem or file_name


def _redacted_name(file_name: str, sha256: str, masker: Masker) -> str:
    return redact(name_from_file(file_name), interaction_id=f"{sha256}:name", masker=masker, profanity=_NO_WORDS).text


def named_from_file(document: ProcedureDocument, masker: Masker) -> ProcedureDocument | None:
    """``document`` with its name taken from its file name, or None when it already has that name.
    For documents read before names came from file names: nothing else about them changes."""
    name = _redacted_name(document.file_name, document.source_sha256, masker)
    if document.name == name and document.name_from_file:
        return None
    return document.model_copy(update={"name": name, "name_from_file": True})


def redact_document(
    extracted: ExtractedDocument, *, file_name: str, modified: date | None, sha256: str, masker: Masker
) -> ProcedureDocument:
    def clean(text: str, label: str):
        return redact(text, interaction_id=f"{sha256}:{label}", masker=masker, profanity=_NO_WORDS)

    sections = []
    for index, section in enumerate(extracted.sections):
        title, text = clean(section.title, f"{index}:title"), clean(section.text, str(index))
        sections.append(
            ProcedureSection(
                index=index,
                title=title.text,
                part=section.part,
                page_start=section.page_start,
                page_end=section.page_end,
                text=text.text,
                pii_masked=len(text.map.spans) + len(title.map.spans),
            )
        )
    return ProcedureDocument(
        file_name=file_name,
        source_sha256=sha256,
        name=_redacted_name(file_name, sha256, masker),  # from the file name, never the front page
        name_from_file=True,
        # From the file name: a front-page name read wrongly must not make one procedure replace
        # another. If file names drift, both stay current and the report lists them.
        procedure_key=procedure_key(file_name) or sha256,
        annual_review_date=extracted.annual_review_date,
        monthly_revision_date=extracted.monthly_revision_date,
        file_date=date_from_file_name(file_name) or modified,
        extractor_version=EXTRACTOR_VERSION,
        redaction_version=redaction_version(masker),
        quality=ExtractionQuality(
            pages=extracted.pages,
            method=extracted.method,
            contents_entries=extracted.contents_entries,
            contents_located=extracted.contents_located,
            tables=extracted.tables,
            skipped_pages=extracted.skipped_pages,
            oversized_sections=extracted.oversized_sections,
        ),
        sections=tuple(sections),
    )


def _rank(document: ProcedureDocument) -> tuple[date, date, date]:
    return (
        document.monthly_revision_date or date.min,
        document.annual_review_date or date.min,
        document.file_date or date.min,
    )


def choose_current(versions: Sequence[ProcedureDocument]) -> tuple[ProcedureDocument, tuple[VersionFlag, ...]]:
    """Latest monthly revision date, then annual review date, then the file's date. Anything
    decided by the file's date, or by nothing at all, is flagged for review."""
    ordered = sorted(versions, key=lambda d: (*_rank(d), d.file_name), reverse=True)
    best = ordered[0]
    flags = []
    runner_up = ordered[1] if len(ordered) > 1 else None
    if runner_up and _rank(runner_up) == _rank(best):
        flags.append(VersionFlag.TIED)
    elif (best.monthly_revision_date is None and best.annual_review_date is None) or (
        runner_up and _rank(runner_up)[:2] == _rank(best)[:2]
    ):
        flags.append(VersionFlag.FILE_DATE_USED)
    return best, tuple(flags)


@dataclass
class Added:
    """What adding to an earlier snapshot did (LDR-0043). File names and keys only."""

    added: list[str] = field(default_factory=list)  # chosen files new to the snapshot
    new_versions: list[str] = field(default_factory=list)  # of those, ones for a procedure already in it
    already_in: list[str] = field(default_factory=list)  # chosen files the snapshot already had
    left_out: list[str] = field(default_factory=list)  # earlier documents dropped, by file name
    dated_by_file: list[str] = field(default_factory=list)  # added and current, version decided by file date


@dataclass
class SnapshotResult:
    ref: str
    snapshot: ProcedureSnapshot
    documents: dict[str, ProcedureDocument]  # by source_sha256
    stored: list[StoredArtifact] = field(default_factory=list)  # to register
    reused: int = 0  # documents taken from the previous snapshot unchanged
    added: Added | None = None  # when built by adding to a base snapshot


def _earlier(
    store, previous: ProcedureSnapshot | None, masker: Masker
) -> dict[str, tuple[str | None, ProcedureDocument]]:
    """Reusable documents by hash. A new extractor or masker means reading them again. A document
    named from its front page is renamed from its file name, and its ref is None: it is stored again."""
    reusable: dict[str, tuple[str | None, ProcedureDocument]] = {}
    for entry in previous.entries if previous else ():
        raw = store.get(entry.document_ref, classification=Classification.INTERNAL, authorization=_READER)
        document = ProcedureDocument.model_validate_json(raw)
        if document.extractor_version == EXTRACTOR_VERSION and document.redaction_version == redaction_version(masker):
            renamed = named_from_file(document, masker)
            reusable[entry.source_sha256] = (entry.document_ref, document) if renamed is None else (None, renamed)
    return reusable


def _store_document(store, document: ProcedureDocument, stored: list[StoredArtifact]) -> str:
    saved = store.put(canonical_json(document), media_type="application/json", classification=Classification.INTERNAL)
    stored.append(saved)
    return saved.metadata.ref


def load_snapshot(store, ref: str) -> ProcedureSnapshot:
    raw = store.get(ref, classification=Classification.INTERNAL, authorization=_READER)
    return ProcedureSnapshot.model_validate_json(raw)


def _matches(entry: ProcedureSnapshotEntry, wanted: str) -> bool:
    folded = wanted.strip().casefold()
    return folded == entry.procedure_key.casefold() or folded in {n.casefold() for n in entry.file_names}


def leave_out_unmatched(base: ProcedureSnapshot, leave_out: Sequence[str]) -> list[str]:
    """The names to leave out that match no document of ``base``: checked before anything is read."""
    return [w for w in leave_out if w.strip() and not any(_matches(e, w) for e in base.entries)]


def build_snapshot(
    source: ProcedureSource,
    *,
    store,
    masker: Masker,
    previous: ProcedureSnapshot | None = None,
    progress: Callable[[int, int, SourceDocument], None] | None = None,
    base: ProcedureSnapshot | None = None,
    leave_out: Sequence[str] = (),
) -> SnapshotResult:
    """With ``base``, the snapshot is ``base``'s documents (none read again; ``leave_out`` drops
    some, by procedure key or file name) plus the source's, and each procedure's current version is
    chosen again: a source document for a procedure ``base`` has becomes its newer version, or not,
    by its dates (LDR-0043). Without it, the snapshot is what the source lists."""
    reusable = _earlier(store, previous, masker)  # with a base, its documents are taken whole below
    documents: dict[str, ProcedureDocument] = {}
    refs: dict[str, tuple[str, str]] = {}  # hash -> (original, document)
    names: dict[str, list[str]] = defaultdict(list)
    failures: list[ProcedureFailure] = []
    stored: list[StoredArtifact] = []
    reused = 0
    added = Added() if base is not None else None
    if base is not None:
        unmatched = leave_out_unmatched(base, leave_out)
        if unmatched:
            raise ValueError(f"nothing in the previous snapshot to leave out as: {', '.join(unmatched)}")
        for entry in base.entries:
            if any(_matches(entry, w) for w in leave_out if w.strip()):
                added.left_out.append(entry.file_names[0])
                continue
            raw = store.get(entry.document_ref, classification=Classification.INTERNAL, authorization=_READER)
            document = ProcedureDocument.model_validate_json(raw)
            document_ref = entry.document_ref
            renamed = named_from_file(document, masker)
            if renamed is not None:  # read before names came from file names
                document, document_ref = renamed, _store_document(store, renamed, stored)
            documents[entry.source_sha256] = document
            refs[entry.source_sha256] = (entry.source_ref, document_ref)
            names[entry.source_sha256] = list(entry.file_names)
            reused += 1
    in_base = set(documents)
    keys_before = {d.procedure_key for d in documents.values()}
    listed = source.list_documents()
    for number, item in enumerate(listed, start=1):
        if progress:
            progress(number, len(listed), item)
        try:
            data = source.fetch(item)
            sha256 = hashlib.sha256(data).hexdigest()
            if sha256 in in_base:
                added.already_in.append(item.name)
                continue
            names[sha256].append(item.name)
            if sha256 in documents:
                continue
            if sha256 in reusable:
                document_ref, document = reusable[sha256]
                if document_ref is None:  # renamed from its file name: store the new version
                    document_ref = _store_document(store, document, stored)
                refs[sha256] = (ref_from_sha256(sha256), document_ref)
                documents[sha256] = document
                reused += 1
                continue
            document = redact_document(
                extract_pdf(data), file_name=item.name, modified=item.modified, sha256=sha256, masker=masker
            )
            original = store.put(data, media_type="application/pdf", classification=Classification.RESTRICTED)
            prepared = store.put(
                canonical_json(document), media_type="application/json", classification=Classification.INTERNAL
            )
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the rest; the type carries no content
            failures.append(ProcedureFailure(file_name=item.name, error=type(exc).__name__))
            continue
        stored += [original, prepared]
        refs[sha256] = (original.metadata.ref, prepared.metadata.ref)
        documents[sha256] = document
    if added is not None:
        for sha256 in documents.keys() - in_base:
            added.added.append(documents[sha256].file_name)
            if documents[sha256].procedure_key in keys_before:
                added.new_versions.append(documents[sha256].file_name)
        added.added.sort()
        added.new_versions.sort()

    groups: dict[str, list[ProcedureDocument]] = defaultdict(list)
    for document in documents.values():
        groups[document.procedure_key].append(document)
    chosen = {key: choose_current(versions) for key, versions in groups.items()}
    entries = []
    for sha256, document in sorted(documents.items(), key=lambda item: (item[1].procedure_key, item[0])):
        best, flags = chosen[document.procedure_key]
        current = best.source_sha256 == sha256
        entries.append(
            ProcedureSnapshotEntry(
                file_names=tuple(sorted(names[sha256])),
                source_sha256=sha256,
                source_ref=refs[sha256][0],
                document_ref=refs[sha256][1],
                procedure_key=document.procedure_key,
                status=ProcedureStatus.CURRENT if current else ProcedureStatus.SUPERSEDED,
                flags=flags if current else (),
            )
        )
    if added is not None:
        fresh = documents.keys() - in_base
        added.dated_by_file = sorted(
            e.file_names[0]
            for e in entries
            if e.source_sha256 in fresh and e.status == ProcedureStatus.CURRENT and e.flags
        )
    name = source.name if base is None else base.source.removesuffix("+added") + "+added"
    snapshot = ProcedureSnapshot(source=name, entries=tuple(entries), failures=tuple(failures))
    saved = store.put(canonical_json(snapshot), media_type="application/json", classification=Classification.INTERNAL)
    return SnapshotResult(saved.metadata.ref, snapshot, documents, [*stored, saved], reused, added)
