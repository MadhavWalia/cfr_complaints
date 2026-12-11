"""Reading a LightRAG file store: the folder LightRAG writes with its default storages.

Ported from AILN GraphRAG (``ailn_graphrag.lightrag_import.folder``, its LDR-0040) for LDR-0049:
cfr's own folder stores are imported into Postgres with it.

The files, as LightRAG 1.5.x writes them (checked against 1.5.8):

- ``kv_store_<namespace>.json``: ``{id: record}`` for ``full_docs``, ``text_chunks``, ``doc_status``,
  ``full_entities``, ``full_relations``, ``entity_chunks``, ``relation_chunks``,
  ``llm_response_cache``;
- ``vdb_<chunks|entities|relationships>.json`` (nano-vectordb): ``embedding_dim``, ``data`` (records
  with ``__id__`` and their meta fields, ``content`` among them) and ``matrix``, the vectors as one
  base64 float32 array whose rows follow ``data``;
- ``graph_chunk_entity_relation.graphml``: the knowledge graph (NetworkX).

The reader is plain file I/O (no LightRAG storage classes, no shared state), so it can read a
folder written by another LightRAG process or version. A workspace's files may sit in a
subfolder named after it.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

KV_NAMESPACES = (
    "full_docs",
    "text_chunks",
    "doc_status",
    "full_entities",
    "full_relations",
    "entity_chunks",
    "relation_chunks",
    "llm_response_cache",
)
VECTOR_NAMESPACES = ("chunks", "entities", "relationships")
GRAPH_FILE = "graph_chunk_entity_relation.graphml"
REQUIRED = ("kv_store_full_docs.json", "kv_store_doc_status.json", "kv_store_text_chunks.json", GRAPH_FILE)


class NotALightRagStoreError(ValueError):
    pass


@dataclass
class VectorFile:
    dimensions: int | None
    records: list[dict[str, Any]]
    vectors: np.ndarray | None  # rows follow ``records``; None when the file has no matrix


@dataclass
class LightRagFolder:
    path: Path
    kv: dict[str, dict[str, dict[str, Any]]]
    vectors: dict[str, VectorFile]
    nodes: list[tuple[str, dict[str, Any]]]
    edges: list[tuple[str, str, dict[str, Any]]]
    fingerprint: str  # identifies the folder's content, so a rerun can tell it is the same import
    warnings: list[str] = field(default_factory=list)
    titles: dict[str, str] = field(default_factory=dict)  # doc id → title, where bundling knew it (LDR-0067)
    bundled: tuple[int, int] | None = None  # (passages, documents) when the folder's passages were bundled

    @property
    def dimensions(self) -> int | None:
        dims = {v.dimensions for v in self.vectors.values() if v.dimensions}
        return dims.pop() if len(dims) == 1 else None

    def counts(self) -> dict[str, int]:
        out = {f"kv.{name}": len(records) for name, records in self.kv.items()}
        out.update({f"vdb.{name}": len(v.records) for name, v in self.vectors.items()})
        out["graph.nodes"], out["graph.edges"] = len(self.nodes), len(self.edges)
        return out


def find_store(path: Path) -> Path:
    """The folder holding the store's files: ``path`` itself, or its one workspace subfolder."""
    path = Path(path).expanduser()
    if not path.is_dir():
        raise NotALightRagStoreError(f"no such folder: {path}")
    if all((path / name).exists() for name in REQUIRED):
        return path
    candidates = [p for p in path.iterdir() if p.is_dir() and all((p / n).exists() for n in REQUIRED)]
    if len(candidates) == 1:
        return candidates[0]
    missing = [n for n in REQUIRED if not (path / n).exists()]
    hint = f"; workspace folders found: {', '.join(p.name for p in candidates)}" if candidates else ""
    raise NotALightRagStoreError(f"{path} is not a LightRAG file store (missing {', '.join(missing)}){hint}")


def read_folder(path: Path) -> LightRagFolder:
    root = find_store(path)
    warnings: list[str] = []
    kv: dict[str, dict[str, dict[str, Any]]] = {}
    digest = hashlib.sha256()
    for name in KV_NAMESPACES:
        file = root / f"kv_store_{name}.json"
        if file.exists():
            data = _json(file)
            if not isinstance(data, dict):
                raise NotALightRagStoreError(f"{file.name} is not a JSON object")
            kv[name] = data
            digest.update(file.name.encode())
            digest.update(str(len(data)).encode())
            digest.update(json.dumps(sorted(data), ensure_ascii=False).encode())
        else:
            kv[name] = {}
            if name != "llm_response_cache":
                warnings.append(f"{file.name} is missing; that storage stays empty")
    vectors = {name: _vectors(root / f"vdb_{name}.json", warnings) for name in VECTOR_NAMESPACES}
    nodes, edges = _graph(root / GRAPH_FILE)
    return LightRagFolder(root, kv, vectors, nodes, edges, digest.hexdigest()[:16], warnings)


def _json(file: Path) -> Any:
    try:
        return json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise NotALightRagStoreError(f"cannot read {file.name}: {type(exc).__name__}") from None


def _vectors(file: Path, warnings: list[str]) -> VectorFile:
    if not file.exists():
        warnings.append(f"{file.name} is missing; its vectors are computed again")
        return VectorFile(None, [], None)
    data = _json(file)
    records = list(data.get("data") or [])
    dims = data.get("embedding_dim")
    matrix = None
    raw = data.get("matrix")
    if raw and isinstance(dims, int) and dims > 0:
        try:
            flat = np.frombuffer(base64.b64decode(raw), dtype=np.float32)
            if flat.size == dims * len(records):
                matrix = flat.reshape(len(records), dims)
            else:
                warnings.append(f"{file.name}: matrix size does not match its records; its vectors are computed again")
        except (ValueError, TypeError):
            warnings.append(f"{file.name}: unreadable matrix; its vectors are computed again")
    return VectorFile(dims if isinstance(dims, int) else None, records, matrix)


def _graph(file: Path) -> tuple[list[tuple[str, dict[str, Any]]], list[tuple[str, str, dict[str, Any]]]]:
    import networkx as nx

    try:
        g = nx.read_graphml(file)
    except Exception as exc:  # noqa: BLE001 - any parse failure: say which file, not its content
        raise NotALightRagStoreError(f"cannot read {file.name}: {type(exc).__name__}") from None
    nodes = [(str(n), dict(attrs)) for n, attrs in g.nodes(data=True)]
    edges = [(str(a), str(b), dict(attrs)) for a, b, attrs in g.edges(data=True)]
    return nodes, edges
