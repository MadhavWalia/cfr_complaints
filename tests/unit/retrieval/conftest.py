"""The engine's stand-in tokenizer, as the procedures' tests use it: tiktoken downloads its encodings."""

from tests.unit.procedures.conftest import fresh_lightrag_state  # noqa: F401 - an autouse fixture
