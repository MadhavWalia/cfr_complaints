"""Deterministic fake model client for tests and offline development."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path

from pydantic import JsonValue

from .client import ModelBlockedError, ModelError, ModelRequest, ModelResponse, ModelUsage, UnredactedPayloadError

FAKE_MODEL_ID = "fake-model"

Responder = Callable[[ModelRequest], Mapping[str, JsonValue]]


class FakeModelClient:
    """Answers from fixtures keyed by ``(program_id, input_hash)``, else a responder.

    Records every request so tests can assert on what was sent. Fixture values
    that are ``ModelError`` subclasses or instances are raised instead of returned.
    A request without an ``output_schema`` is answered as the gateway does, ``{"text": ...}``.
    """

    def __init__(
        self,
        fixtures: Mapping[tuple[str, str], Mapping[str, JsonValue] | ModelError | type[ModelError]] | None = None,
        *,
        responder: Responder | None = None,
        tokens_per_char: float = 0.25,
    ) -> None:
        self.fixtures = dict(fixtures or {})
        self.responder = responder
        self.tokens_per_char = tokens_per_char
        self.requests: list[ModelRequest] = []

    @classmethod
    def from_file(cls, path: Path, **kwargs) -> FakeModelClient:
        """Load ``[{"program_id": ..., "input_hash": ..., "output": {...}}, ...]``."""
        entries = json.loads(path.read_text())
        return cls({(e["program_id"], e["input_hash"]): e["output"] for e in entries}, **kwargs)

    async def complete(self, request: ModelRequest) -> ModelResponse:
        if not request.redacted:
            raise UnredactedPayloadError(f"{request.program_id}: payload not marked redacted")
        self.requests.append(request)
        key = (request.program_id, request.input_hash)
        if key in self.fixtures:
            answer = self.fixtures[key]
        elif self.responder is not None:
            answer = self.responder(request)
        else:
            raise LookupError(f"no fake response for {request.program_id} input {request.input_hash[:12]}")
        if isinstance(answer, type) and issubclass(answer, ModelError):
            raise answer(f"fake {answer.__name__}")
        if isinstance(answer, ModelError):
            raise answer
        output = dict(answer)
        if request.output_schema is None and not (output.keys() == {"text"} and isinstance(output["text"], str)):
            raise TypeError(f"{request.program_id} asked for text: a client answers it with {{'text': ...}} only")
        prompt_chars = (
            len(request.instructions)
            + len(json.dumps(request.inputs, sort_keys=True))
            + sum(len(t.content) for t in request.messages)
        )
        usage = ModelUsage(
            input_tokens=int(prompt_chars * self.tokens_per_char),
            output_tokens=int(len(json.dumps(output, sort_keys=True)) * self.tokens_per_char),
        )
        return ModelResponse(output=output, usage=usage, model_id=FAKE_MODEL_ID)


class FakeEmbeddingClient:
    """Deterministic vectors from hashed words, so texts sharing words are close.

    A text holding a word in ``blocked`` fails its whole call, like a firewall block.
    """

    model_id = "fake-embedding"

    def __init__(self, *, dimensions: int = 256, blocked: Collection[str] = ()) -> None:
        self.dimensions = dimensions
        self.blocked = set(blocked)
        self.calls: list[list[str]] = []

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in re.findall(r"[a-z0-9]+", text.lower()) or [text]:  # no model gives a zero vector
            vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % self.dimensions] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    async def embed(self, texts: Sequence[str], *, purpose: str, redacted: bool) -> list[list[float]]:
        if not redacted:
            raise UnredactedPayloadError(f"{purpose}: payload not marked redacted")
        self.calls.append(list(texts))
        if any(word in text for text in texts for word in self.blocked):
            raise ModelBlockedError(f"{purpose}: blocked")
        return [self._vector(text) for text in texts]
