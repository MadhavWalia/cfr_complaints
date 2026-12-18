from __future__ import annotations

import asyncio
import math
from typing import Any

import pytest

from cfr_v2.llm import (
    ModelBlockedError,
    ModelOutputInvalidError,
    ModelRateLimitedError,
    ModelRequest,
    ModelTimeoutError,
    UnredactedPayloadError,
    embed_allowing_blocks,
)

SECRET = "Jane Doe card 4111"  # in every request: must never be in an error
SCHEMA = {"title": "Answer", "type": "object", "properties": {"items": {"type": "array"}}}
ANSWER = {"items": [{"name": "late fee"}]}
TEXT = "a plain answer"


def chat_request(*, schema: dict | None = SCHEMA, redacted: bool = True) -> ModelRequest:
    return ModelRequest(
        program_id="contract",
        program_version="v1",
        case_id="run-1",
        task_id="t",
        instructions="List them.",
        inputs={"transcript": SECRET},
        redacted=redacted,
        output_schema=schema,
    )


class ModelClientContract:
    """A chat model client. The subclass builds one that behaves in each way."""

    def answering(self) -> Any:
        """Gives ``ANSWER`` when asked for JSON and ``TEXT`` when asked for text."""
        raise NotImplementedError

    def failing(self, error: type[Exception]) -> Any:
        """Fails every call in the way that ends in ``error``."""
        raise NotImplementedError

    def test_a_schema_gets_a_json_object_and_the_usage(self):
        response = asyncio.run(self.answering().complete(chat_request()))
        assert response.output == ANSWER and response.model_id
        assert response.usage.input_tokens > 0 and response.usage.output_tokens > 0

    def test_no_schema_gets_text_under_one_key(self):
        response = asyncio.run(self.answering().complete(chat_request(schema=None)))
        assert response.output == {"text": TEXT}

    def test_changing_one_answer_doesnt_change_the_next(self):
        client = self.answering()
        first = asyncio.run(client.complete(chat_request()))
        first.output["items"].append("mine")
        first.output["items"][0]["name"] = "mine"
        assert asyncio.run(client.complete(chat_request())).output == ANSWER

    @pytest.mark.parametrize(
        "error", [ModelBlockedError, ModelRateLimitedError, ModelTimeoutError, ModelOutputInvalidError]
    )
    def test_a_failure_is_one_of_ours_and_never_quotes_the_request(self, error):
        with pytest.raises(error) as caught:
            asyncio.run(self.failing(error).complete(chat_request()))
        assert type(caught.value) is error and SECRET not in str(caught.value)

    def test_text_not_marked_redacted_is_refused(self):
        with pytest.raises(UnredactedPayloadError) as caught:
            asyncio.run(self.answering().complete(chat_request(redacted=False)))
        assert SECRET not in str(caught.value)


class EmbeddingClientContract:
    """An embedding client. ``blocking`` refuses any call with a text holding "forbidden"."""

    def answering(self) -> Any:
        raise NotImplementedError

    def blocking(self) -> Any:
        raise NotImplementedError

    @staticmethod
    def embed(client: Any, texts: list[str], *, redacted: bool = True) -> list[list[float]]:
        return asyncio.run(client.embed(texts, purpose="contract", redacted=redacted))

    def test_each_text_gets_one_vector_in_order(self):
        client = self.answering()
        texts = ["late fee", "lost card", "closed account", "late fee", "annual fee"]  # more than one batch
        vectors = self.embed(client, texts)
        assert [len(v) for v in vectors] == [client.dimensions] * len(texts) and client.model_id
        assert vectors == [self.embed(client, [t])[0] for t in texts]
        assert vectors[0] == vectors[3] != vectors[1]

    def test_a_vector_has_a_direction(self):
        """Stores rank by cosine: a zero vector has none, and Postgres gives NaN for its distance."""
        for vector in self.embed(self.answering(), ["late fee", "—", "延滞料"]):
            assert math.isclose(math.sqrt(sum(x * x for x in vector)), 1.0, abs_tol=1e-6)

    def test_no_texts_get_no_vectors(self):
        assert self.embed(self.answering(), []) == []

    def test_text_not_marked_redacted_is_refused(self):
        with pytest.raises(UnredactedPayloadError) as caught:
            self.embed(self.answering(), [SECRET], redacted=False)
        assert SECRET not in str(caught.value)

    def test_a_blocked_text_fails_its_call_and_only_itself_when_blocks_are_allowed(self):
        client = self.blocking()
        texts = ["late fee", "forbidden words", "lost card"]
        with pytest.raises(ModelBlockedError) as caught:
            self.embed(client, texts)
        assert "forbidden" not in str(caught.value)
        found = asyncio.run(embed_allowing_blocks(client, texts, purpose="contract", redacted=True))
        assert [v is None for v in found] == [False, True, False]
