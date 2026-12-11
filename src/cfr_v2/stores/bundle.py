"""Bundling a passage store's documents into one document per procedure (LDR-0049 decision 5).

Ported from AILN GraphRAG (``ailn_graphrag.lightrag_import.bundle``, its LDR-0067), with three
changes: the renames it needs are here (AILN's also rename to AILN's own names, which cfr doesn't);
a procedure's content joins its sections with ``SECTION_SEPARATOR``, so rebuilding it splits it the
way a new build does; and ``bundle_passages`` refuses a folder that isn't a passage store.

A store built a passage at a time holds every section of a procedure as its own LightRAG
document, ``p-<source sha256[:16]>-<section NNNN>`` (its id and its file name), whose text
starts ``Procedure: <name>`` / ``Section: <title>``. Imported as it is, the Documents page would list
sections, so the import first rewrites the folder's records into one document per procedure:

- the document is ``p-<sha16>``, named after the procedure; its content is its sections' texts in
  section order;
- its chunks are its sections' chunks, in that order, renumbered ``p-<sha16>-chunk-NNN`` (their text,
  vectors and extraction are untouched, so the graph keeps citing them);
- its status is processed only when every section was; its entity and relation lists are the
  sections' together.

Everything else (the graph, the vectors, the chunk tracking, the extraction cache) only changes the
ids and names it cites. The folder is bundled only when every document in it is such a passage, so
any other store imports exactly as before. No model call: nothing is extracted or embedded again.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Any

from cfr_v2.procedures.sections import SECTION_SEPARATOR

from .folder import LightRagFolder, VectorFile

SEP = "<SEP>"
CHUNK_MARK = "-chunk-"

PASSAGE = re.compile(r"^p-([0-9a-f]{16})-(\d{4})$")
PROCEDURE = re.compile(r"^Procedure:\s*(.+?)\s*$", re.MULTILINE)
SUMMARY_CHARS = 250  # LightRAG's content_summary length (utils.get_content_summary)
UNFINISHED_ORDER = ("failed", "pending", "parsing", "analyzing", "processing")


class NotAPassageStoreError(ValueError):
    """The folder isn't a store built a section per document (``p-<sha16>-<NNNN>``)."""


@dataclass
class Renames:
    """Old ids → new (everywhere but ``file_path`` fields) and old file names → new (``file_path``
    fields only). A passage store's documents have the same string as id and name, so one map would
    turn an id into a name. Replaces a string, or a ``<SEP>``-joined part of one, only when it is
    exactly an old id or name: text that merely mentions one is left alone."""

    ids: dict[str, str] = field(default_factory=dict)
    names: dict[str, str] = field(default_factory=dict)

    def apply(self, value: Any, *, name: bool = False) -> Any:
        if isinstance(value, str):
            table = self.names if name else self.ids
            if value in table:
                return table[value]
            if SEP in value:  # once each: two old parts can become one new one
                return SEP.join(dict.fromkeys(table.get(part, part) for part in value.split(SEP)))
            return value
        if isinstance(value, dict):
            return {
                self.apply(k) if isinstance(k, str) else k: self.apply(v, name=k == "file_path")
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [self.apply(v, name=name) for v in value]
        return value

    def key(self, old: str) -> str:
        return self.ids.get(old, old)


def is_duplicate(key: str, row: dict[str, Any]) -> bool:
    return key.startswith("dup-") or bool((row.get("metadata") or {}).get("is_duplicate"))


def bundle_passages(source: LightRagFolder) -> LightRagFolder:
    """``source`` with its passages bundled per procedure; ``NotAPassageStoreError`` when it isn't a
    passage store. A new object: ``source`` is untouched."""
    statuses = {k: v for k, v in source.kv["doc_status"].items() if not is_duplicate(k, v)}
    if not statuses or not all(PASSAGE.match(k) for k in statuses):
        raise NotAPassageStoreError(
            f"{source.path} isn't a procedure store built a section per document (p-<sha16>-<NNNN>)"
        )
    members: dict[str, list[str]] = defaultdict(list)
    for key in sorted(statuses, key=lambda k: PASSAGE.match(k).group(2)):  # type: ignore[union-attr]
        members[f"p-{PASSAGE.match(key).group(1)}"].append(key)  # type: ignore[union-attr]

    docs, chunks = source.kv["full_docs"], source.kv["text_chunks"]
    titles = {g: _procedure(docs, ids) or g for g, ids in members.items()}
    taken = list(titles.values())
    names = {
        g: _file_name(t if taken.count(t) == 1 else f"{t} ({g.removeprefix('p-')[:8]})") for g, t in titles.items()
    }
    ids: dict[str, str] = {}
    file_names: dict[str, str] = {}
    chunk_lists: dict[str, list[str]] = {}
    for group, passages in members.items():
        ordered: list[str] = []
        for passage in passages:
            ids[passage] = group
            file_names[str(statuses[passage].get("file_path") or passage)] = names[group]
            ordered += _chunks_of(passage, statuses[passage], chunks)
        chunk_lists[group] = []
        for n, old in enumerate(ordered):
            ids[old] = new = f"{group}{CHUNK_MARK}{n:03d}"
            chunk_lists[group].append(new)
    walk = Renames(ids, file_names)

    kv = {ns: {walk.key(k): walk.apply(v) for k, v in records.items()} for ns, records in source.kv.items()}
    kv["text_chunks"] = {
        k: {**v, "chunk_order_index": int(k.rpartition(CHUNK_MARK)[2])} if CHUNK_MARK in k else v
        for k, v in kv["text_chunks"].items()
    }
    for ns in ("full_docs", "doc_status", "full_entities", "full_relations"):
        kept = {k: v for k, v in source.kv[ns].items() if k not in ids}
        kv[ns] = {k: walk.apply(v) for k, v in kept.items()}
    for group, passages in members.items():
        content = SECTION_SEPARATOR.join(str((docs.get(p) or {}).get("content") or "") for p in passages)
        kv["full_docs"][group] = _document(group, names[group], content, [docs.get(p) or {} for p in passages])
        kv["doc_status"][group] = _status(names[group], content, chunk_lists[group], [statuses[p] for p in passages])
        _merge_lists(kv["full_entities"], group, "entity_names", [source.kv["full_entities"].get(p) for p in passages])
        _merge_lists(
            kv["full_relations"], group, "relation_pairs", [source.kv["full_relations"].get(p) for p in passages]
        )

    vectors = {
        ns: VectorFile(v.dimensions, [_vector_record(walk, r, ns) for r in v.records], v.vectors)
        for ns, v in source.vectors.items()
    }
    nodes = [(n, walk.apply(attrs)) for n, attrs in source.nodes]
    edges = [(a, b, walk.apply(attrs)) for a, b, attrs in source.edges]
    return replace(
        source,
        kv=kv,
        vectors=vectors,
        nodes=nodes,
        edges=edges,
        titles={g: titles[g] for g in members},
        bundled=(len(statuses), len(members)),
    )


def _procedure(docs: dict[str, dict[str, Any]], passages: list[str]) -> str | None:
    for passage in passages:
        found = PROCEDURE.search(str((docs.get(passage) or {}).get("content") or ""))
        if found:
            return found.group(1)
    return None


def _file_name(title: str) -> str:
    """The bundled document's LightRAG name: its title, without the path separators that would cut
    it to its last part."""
    return re.sub(r"[\\/]+", "-", title).strip() or "procedure"


def _chunks_of(passage: str, status: dict[str, Any], chunks: dict[str, dict[str, Any]]) -> list[str]:
    listed = [c for c in status.get("chunks_list") or [] if c in chunks]
    if listed:
        return listed
    own = [k for k, v in chunks.items() if v.get("full_doc_id") == passage]
    return sorted(own, key=lambda k: chunks[k].get("chunk_order_index") or 0)


def _document(group: str, name: str, content: str, parts: list[dict[str, Any]]) -> dict[str, Any]:
    first = parts[0] if parts else {}
    times = [p.get("create_time") for p in parts if isinstance(p.get("create_time"), int)]
    updates = [p.get("update_time") for p in parts if isinstance(p.get("update_time"), int)]
    return {
        **first,
        "content": content,
        "file_path": name,
        "content_hash": hashlib.md5(content.encode("utf-8")).hexdigest(),  # LightRAG's dedupe hash, not security
        **({"create_time": min(times)} if times else {}),
        **({"update_time": max(updates)} if updates else {}),
        "_id": group,
    }


def _status(name: str, content: str, chunk_list: list[str], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Processed only when every section was; else the furthest-from-done state among them."""
    states = [str(r.get("status") or "unknown") for r in rows]
    status = next((s for s in UNFINISHED_ORDER if s in states), None) or (
        "processed" if all(s == "processed" for s in states) else states[0]
    )
    first = rows[0]
    errors = [str(r["error_msg"]) for r in rows if r.get("error_msg")]
    created = [str(r["created_at"]) for r in rows if r.get("created_at")]
    updated = [str(r["updated_at"]) for r in rows if r.get("updated_at")]
    out = {
        **first,
        "status": status,
        "content_summary": content.strip()[:SUMMARY_CHARS] + ("..." if len(content.strip()) > SUMMARY_CHARS else ""),
        "content_length": len(content),
        "file_path": name,
        "chunks_list": chunk_list,
        "chunks_count": len(chunk_list),
        "content_hash": hashlib.md5(content.encode("utf-8")).hexdigest(),
        **({"created_at": min(created)} if created else {}),
        **({"updated_at": max(updated)} if updated else {}),
    }
    out.pop("error_msg", None)
    if errors and status != "processed":
        out["error_msg"] = errors[0]
    return out


def _merge_lists(target: dict[str, Any], group: str, field: str, rows: list[dict[str, Any] | None]) -> None:
    present = [r for r in rows if r]
    if not present:
        return
    seen: dict[str, Any] = {}
    for row in present:
        for item in row.get(field) or []:
            seen.setdefault(repr(item), item)
    times = [r.get("create_time") for r in present if isinstance(r.get("create_time"), int)]
    target[group] = {
        **present[0],
        field: list(seen.values()),
        "count": len(seen),
        **({"create_time": min(times)} if times else {}),
        "_id": group,
    }


def _vector_record(walk: Renames, record: dict[str, Any], ns: str) -> dict[str, Any]:
    out = {k: (v if k.startswith("__") else walk.apply(v, name=k == "file_path")) for k, v in record.items()}
    if ns == "chunks" and "__id__" in record:
        out["__id__"] = walk.key(record["__id__"])
    return out
