"""Every contract is immutable and refuses unknown fields: hashes of contracts identify work, so an
object must not change after it is hashed, nor silently lose a field it doesn't know.

``frozen`` is shallow: it stops ``contract.items = ...``, not ``contract.items.append(...)``. So the
fields must hold immutable types too.
"""

from __future__ import annotations

import importlib
import types
from collections.abc import Iterator
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal, Union, get_args, get_origin

import pytest
from pydantic import AwareDatetime, BaseModel

from cfr_v2.contracts._base import Contract

SRC = Path(__file__).resolve().parents[3] / "src"
SCALARS = (str, int, float, bool, bytes, date, datetime, AwareDatetime, types.NoneType)

# Fields that can still be changed in place, all but ``case_note_refs`` because they hold any JSON. Treat
# them as read-only. Don't add to the list: give a new field a contract, or a tuple of them.
KNOWN_MUTABLE_FIELDS = {
    "CapabilityDescriptor.parameter_schema",
    "EvidenceFact.value",
    "IngestionRequest.case_metadata",
    "IngestionRequest.case_note_refs",
    "IngestionRequest.evaluation_labels",
    "ModelRequest.inputs",
    "ModelRequest.output_schema",
    "ModelResponse.output",
    "ObservedFact.value",
}


def _subclasses(cls: type) -> Iterator[type]:
    for sub in cls.__subclasses__():
        yield sub
        yield from _subclasses(sub)


def _all_contracts() -> list[type[Contract]]:
    """Every contract in ``src``, wherever it is defined: the modules that name ``Contract`` are imported."""
    for path in sorted((SRC / "cfr_v2").rglob("*.py")):
        if "(Contract" in path.read_text(encoding="utf-8"):
            importlib.import_module(".".join(path.relative_to(SRC).with_suffix("").parts))
    found = {c for c in _subclasses(Contract) if c.__module__.startswith("cfr_v2.")}
    return sorted(found, key=lambda c: (c.__module__, c.__qualname__))


CONTRACTS = _all_contracts()


def is_immutable(annotation: Any) -> bool:
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Literal:
        return True
    if origin is Annotated:
        return is_immutable(args[0])
    if origin in (tuple, frozenset, Union, types.UnionType):
        return all(is_immutable(a) for a in args if a is not Ellipsis)
    return isinstance(annotation, type) and (annotation in SCALARS or issubclass(annotation, (Contract, Enum)))


def mutable_fields(contract: type[BaseModel]) -> set[str]:
    return {
        f"{contract.__name__}.{name}"
        for name, field in contract.model_fields.items()
        if not is_immutable(field.annotation)
    }


def test_the_contracts_were_found():
    assert len(CONTRACTS) > 80
    assert {"cfr_v2.contracts.planning", "cfr_v2.llm.client"} <= {c.__module__ for c in CONTRACTS}


@pytest.mark.parametrize("contract", CONTRACTS, ids=lambda c: c.__name__)
def test_a_contract_is_frozen_and_refuses_unknown_fields(contract):
    """A contract that sets its own ``model_config`` can loosen what it inherits."""
    assert contract.model_config.get("frozen") is True
    assert contract.model_config.get("extra") == "forbid"


def test_models_in_the_contracts_package_are_contracts():
    models = {m for m in _subclasses(BaseModel) if m.__module__.startswith("cfr_v2.contracts.")}
    assert not {m.__name__ for m in models if not issubclass(m, Contract)}


def test_contract_fields_hold_immutable_types():
    found = set().union(*(mutable_fields(c) for c in CONTRACTS))
    assert not found - KNOWN_MUTABLE_FIELDS, f"new: {sorted(found - KNOWN_MUTABLE_FIELDS)}"
    assert not KNOWN_MUTABLE_FIELDS - found, f"fixed, remove: {sorted(KNOWN_MUTABLE_FIELDS - found)}"


def test_mutable_types_are_seen_wherever_they_sit():
    for annotation in (list[str], dict[str, int], set[str], list, Any, tuple[list[str], ...], str | dict[str, str]):
        assert not is_immutable(annotation), annotation
    for annotation in (str | None, tuple[str, ...], frozenset[int], Literal["a"], AwareDatetime, Contract):
        assert is_immutable(annotation), annotation
