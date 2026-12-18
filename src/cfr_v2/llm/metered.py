from __future__ import annotations

from .client import ModelClient, ModelRequest, ModelResponse


class Metered:
    """Counts calls and tokens while delegating to another client, for a trial's summary."""

    def __init__(self, inner: ModelClient) -> None:
        self.inner = inner
        self.input_tokens = self.output_tokens = self.calls = 0

    async def complete(self, request: ModelRequest) -> ModelResponse:
        response = await self.inner.complete(request)
        self.calls += 1
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens
        return response
