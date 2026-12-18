"""The fake model clients do what the gateway clients do. The gateway's model is scripted: nothing is called."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from types import SimpleNamespace

import pytest

from cfr_v2.llm import (
    EmbeddingSettings,
    FakeEmbeddingClient,
    FakeModelClient,
    GatewayEmbeddingClient,
    GatewayModelClient,
    GatewaySettings,
    ModelBlockedError,
    ModelOutputInvalidError,
    ModelRateLimitedError,
    ModelTimeoutError,
)
from tests.contracts.model_clients import (
    ANSWER,
    SECRET,
    TEXT,
    EmbeddingClientContract,
    ModelClientContract,
    chat_request,
)

SETTINGS = GatewaySettings(
    max_attempts=2,
    backoff_base_sec=0.001,
    backoff_max_sec=0.002,
    call_deadline_sec=0.2,
    rate_limit_cooldown_sec=0.05,
    rate_limit_cooldown_max_sec=0.1,
)


class HttpError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"{status} about {SECRET}")
        self.status_code = status


class Chat:
    """Shaped like safechain's chat model."""

    redaction = SimpleNamespace(mode="disabled")

    def __init__(self, failure: Exception | None = None, content: str | None = None) -> None:
        self.failure, self.content = failure, content

    async def ainvoke(self, messages, **kwargs):
        if self.failure is not None:
            raise self.failure
        content = self.content or (json.dumps(ANSWER) if "response_format" in kwargs else TEXT)
        return SimpleNamespace(
            content=content,
            usage_metadata={"input_tokens": 12, "output_tokens": 3},
            response_metadata={"finish_reason": "stop"},
            additional_kwargs={},
        )


def _gateway(chat: Chat) -> GatewayModelClient:
    async def factory(key, params):
        return chat

    return GatewayModelClient(SETTINGS, model_factory=factory)


class TestGateway(ModelClientContract):
    def answering(self):
        return _gateway(Chat())

    def failing(self, error):
        return _gateway(
            {
                ModelBlockedError: Chat(HttpError(403)),
                ModelRateLimitedError: Chat(HttpError(429)),
                ModelTimeoutError: Chat(TimeoutError(SECRET)),
                ModelOutputInvalidError: Chat(content=f'{{"items": ["{SECRET}'),  # cut off
            }[error]
        )


class TestFake(ModelClientContract):
    def answering(self):
        return FakeModelClient(responder=lambda r: ANSWER if r.output_schema else {"text": TEXT})

    def failing(self, error):
        return FakeModelClient(responder=lambda r: error)

    def test_a_reply_the_gateway_couldnt_give_is_refused(self):
        for reply in (ANSWER, {"text": 1}, {"text": TEXT, "more": 1}):
            with pytest.raises(TypeError, match="asked for text"):
                asyncio.run(FakeModelClient(responder=lambda r, reply=reply: reply).complete(chat_request(schema=None)))


class Embeddings:
    """Shaped like safechain's embedding model: unit vectors, as text-embedding-3 gives."""

    redaction = SimpleNamespace(mode="disabled")

    def embed_documents(self, batch):
        if any("forbidden" in text for text in batch):
            raise HttpError(403)
        return [self._vector(text) for text in batch]

    @staticmethod
    def _vector(text: str) -> list[float]:
        angle = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        return [math.cos(angle), math.sin(angle), 0.0]


class TestGatewayEmbeddings(EmbeddingClientContract):
    def answering(self):
        async def factory(key, params):
            return Embeddings()

        return GatewayEmbeddingClient(EmbeddingSettings(dimensions=3, batch_size=2), model_factory=factory)

    blocking = answering


class TestFakeEmbeddings(EmbeddingClientContract):
    def answering(self):
        return FakeEmbeddingClient()

    def blocking(self):
        return FakeEmbeddingClient(blocked={"forbidden"})
