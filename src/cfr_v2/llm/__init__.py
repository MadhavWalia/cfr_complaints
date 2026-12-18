"""P5 — model gateway client. See lld/modules/p5-llm-gateway/README.md and LDR-0013."""

from __future__ import annotations

from .bridge import ModelLoop, close_model_loop, model_loop
from .budget import BudgetTracker, case_budget
from .client import (
    BudgetExhaustedError,
    ModelBlockedError,
    ModelClient,
    ModelConfigError,
    ModelError,
    ModelOutputInvalidError,
    ModelRateLimitedError,
    ModelRequest,
    ModelResponse,
    ModelTimeoutError,
    ModelUsage,
    PermanentModelError,
    RetryableModelError,
    UnredactedPayloadError,
)
from .embeddings import (
    EmbeddingClient,
    EmbeddingSettings,
    GatewayEmbeddingClient,
    embed_allowing_blocks,
)
from .fake import FAKE_MODEL_ID, FakeEmbeddingClient, FakeModelClient
from .gateway import Classified, Failure, GatewayModelClient, classify, safechain_model
from .limiter import RateGate
from .metered import Metered
from .settings import GatewaySettings

__all__ = [
    "FAKE_MODEL_ID",
    "BudgetExhaustedError",
    "BudgetTracker",
    "Classified",
    "EmbeddingClient",
    "EmbeddingSettings",
    "Failure",
    "FakeEmbeddingClient",
    "FakeModelClient",
    "GatewayEmbeddingClient",
    "GatewayModelClient",
    "GatewaySettings",
    "Metered",
    "ModelBlockedError",
    "ModelClient",
    "ModelConfigError",
    "ModelError",
    "ModelLoop",
    "ModelOutputInvalidError",
    "ModelRateLimitedError",
    "ModelRequest",
    "ModelResponse",
    "ModelTimeoutError",
    "ModelUsage",
    "PermanentModelError",
    "RateGate",
    "RetryableModelError",
    "UnredactedPayloadError",
    "case_budget",
    "classify",
    "close_model_loop",
    "embed_allowing_blocks",
    "model_loop",
    "safechain_model",
]
