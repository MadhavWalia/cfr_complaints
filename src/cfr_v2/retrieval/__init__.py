"""C07, evidence retrieval: an adapter per service behind one contract (lld/components/c07-retrieval)."""

from .adapter import (
    EvidenceAdapter,
    RetrievalContext,
    RetrievalFailedError,
    RetrievalSettings,
    ServiceUnavailableError,
    run_retrieval,
)
from .documents import DocumentSearchAdapter, document_adapters

__all__ = [
    "DocumentSearchAdapter",
    "EvidenceAdapter",
    "RetrievalContext",
    "RetrievalFailedError",
    "RetrievalSettings",
    "ServiceUnavailableError",
    "document_adapters",
    "run_retrieval",
]
