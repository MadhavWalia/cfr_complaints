"""Which package may import which. Read from the source with ``ast``, so imports inside functions count too.

``KNOWN_*`` lists hold today's exceptions. They only shrink: a new violation fails, and so does an
entry that no longer applies, so a fix also removes its entry. Don't add an entry to get past a
failure: move the shared code to a package both sides may import.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
ROOT = "cfr_v2"

# The foundation modules (P1-P6 less the runtime) and all each may import. Components build on these.
FOUNDATIONS = {
    "contracts": set(),
    "telemetry": set(),
    "xlsx": set(),
    "case_numbers": set(),
    "state": {"contracts", "telemetry"},
    "llm": {"contracts", "telemetry"},
    "redaction": {"contracts", "telemetry"},
    "artifacts": {"contracts", "telemetry", "state"},
    "registry": {"contracts", "telemetry", "state", "artifacts", "xlsx"},
    "results": {"contracts", "telemetry", "state", "artifacts"},
}

# C02-C08, which the worker runs. A stage is a function of its input: it takes the stage interface from
# the runtime and nothing else, and gets other stages' results as artifacts. Commands may wire stages
# together. Intake isn't one: it submits runs.
STAGES = {"understanding", "selection", "routing", "planning", "verification", "retrieval", "coverage"}
STAGE_INTERFACE = "cfr_v2.runtime.stages"
SHARED_BY_STAGES = {"cfr_v2.routing.verticals"}  # reference data: the vertical definitions

# The console shows what the pipeline does: the pipeline must run, and be tested, without it.
KNOWN_CONSOLE_IMPORTS: set[str] = set()
# A ``__main__`` is a command. Code two packages need belongs in a module of its own.
KNOWN_COMMAND_IMPORTS: set[str] = set()
KNOWN_PRIVATE_IMPORTS = {
    "cfr_v2.optimize.runner -> cfr_v2.llm.dspy_lm._ADAPTER",
    "cfr_v2.optimize.runner -> cfr_v2.llm.dspy_lm._model_error",
    "cfr_v2.optimize.session -> cfr_v2.llm.dspy_lm._model_error",
}
# Packages that import each other while loading: which one is imported first decides whether it works.
KNOWN_CYCLES: set[frozenset[str]] = set()
# And counting the imports inside functions too, but not those of commands, which wire things together:
# putting an import in a function hides a loop, it doesn't undo it. ``runtime/rerun.py`` reads intake's settings.
KNOWN_HIDDEN_CYCLES = {frozenset({"intake", "runtime"})}


@dataclass(frozen=True)
class Import:
    source: str  # the importing module
    target: str  # the imported module
    name: str | None  # what is taken from it; None when it is the module itself
    at_load: bool  # runs when the module loads: not inside a function, not only for type checking

    @property
    def packages(self) -> tuple[str, str]:
        return package(self.source), package(self.target)

    def __str__(self) -> str:
        return f"{self.source} -> {self.target}"


def package(module: str) -> str:
    return (module.split(".") + [""])[1]


def module_name(path: Path) -> str:
    return ".".join(path.relative_to(SRC).with_suffix("").parts).removesuffix(".__init__")


def _type_checking(node: ast.AST) -> bool:
    return isinstance(node, ast.If) and getattr(node.test, "id", getattr(node.test, "attr", None)) == "TYPE_CHECKING"


def _statements(node: ast.AST, at_load: bool = True) -> Iterator[tuple[ast.Import | ast.ImportFrom, bool]]:
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        yield node, at_load
    elif _type_checking(node):
        for child in node.body:
            yield from _statements(child, False)
        for child in node.orelse:
            yield from _statements(child, at_load)
    else:
        inside = at_load and not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        for child in ast.iter_child_nodes(node):
            yield from _statements(child, inside)


def imports_of(source: str, code: str, modules: set[str], *, is_package: bool = False) -> Iterator[Import]:
    """The ``cfr_v2`` imports in one module's code, relative ones resolved."""
    here = source.split(".") if is_package else source.split(".")[:-1]
    for node, at_load in _statements(ast.parse(code)):
        if isinstance(node, ast.Import):
            found = [(alias.name, None) for alias in node.names]
        else:
            base = here[: len(here) - node.level + 1] if node.level else []
            module = ".".join([*base, *([node.module] if node.module else [])])
            # ``from package import module`` imports the module, not a name
            found = [
                (f"{module}.{a.name}", None) if f"{module}.{a.name}" in modules else (module, a.name)
                for a in node.names
            ]
        for target, name in found:
            if target == ROOT or target.startswith(f"{ROOT}."):
                yield Import(source, target, name, at_load)


FILES = {module_name(path): path for path in sorted((SRC / ROOT).rglob("*.py"))}


def is_command(code: str) -> bool:
    """Run with ``python -m``: it has a main guard."""
    return any(
        isinstance(n, ast.If) and "__name__" in ast.dump(n.test) and "__main__" in ast.dump(n.test)
        for n in ast.parse(code).body
    )


COMMANDS = {name for name, path in FILES.items() if is_command(path.read_text(encoding="utf-8"))}


def _read_all() -> list[Import]:
    return [
        found
        for name, path in FILES.items()
        for found in imports_of(
            name, path.read_text(encoding="utf-8"), set(FILES), is_package=path.name == "__init__.py"
        )
    ]


IMPORTS = _read_all()


def foundation_violations(imports: Iterable[Import]) -> set[str]:
    return {
        str(i)
        for i in imports
        if (ends := i.packages)[0] in FOUNDATIONS and ends[1] not in FOUNDATIONS[ends[0]] | {ends[0]}
    }


def console_imports(imports: Iterable[Import]) -> set[str]:
    return {str(i) for i in imports if i.packages[1] == "console" and i.packages[0] != "console"}


def command_imports(imports: Iterable[Import]) -> set[str]:
    return {str(i) for i in imports if i.target.endswith(".__main__") and i.packages[0] != i.packages[1]}


def private_imports(imports: Iterable[Import]) -> set[str]:
    found = set()
    for i in imports:
        path = f"{i.target}.{i.name}" if i.name else i.target
        private = any(p.startswith("_") and not p.startswith("__") for p in path.split("."))
        if private and i.packages[0] != i.packages[1]:
            found.add(f"{i.source} -> {path}")
    return found


def stage_runtime_imports(imports: Iterable[Import], commands: set[str]) -> set[str]:
    return {
        str(i)
        for i in imports
        if i.packages[0] in STAGES
        and i.packages[1] == "runtime"
        and i.target != STAGE_INTERFACE
        and i.source not in commands
    }


def stage_to_stage_imports(imports: Iterable[Import], commands: set[str]) -> set[str]:
    return {
        str(i)
        for i in imports
        if set(i.packages) <= STAGES
        and i.packages[0] != i.packages[1]
        and i.target not in SHARED_BY_STAGES
        and i.source not in commands
    }


def store_reads(code: str) -> list[int]:
    """Lines that read an artifact from the store: ``.get(ref, classification=...)``."""
    return [
        node.lineno
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", None) == "get"
        and any(k.arg == "classification" for k in node.keywords)
    ]


def package_cycles(imports: Iterable[Import]) -> set[frozenset[str]]:
    """Groups of packages that reach each other through imports made while loading."""
    graph: dict[str, set[str]] = defaultdict(set)
    for i in imports:
        if i.at_load and i.packages[0] != i.packages[1]:
            graph[i.packages[0]].add(i.packages[1])

    def reached(start: str) -> set[str]:
        seen: set[str] = set()
        todo = [start]
        while todo:
            for following in graph.get(todo.pop(), set()) - seen:
                seen.add(following)
                todo.append(following)
        return seen

    reach = {name: reached(name) for name in list(graph)}
    return {frozenset(b for b in reach[a] if a in reach.get(b, set())) for a in reach if a in reach[a]}


def hidden_cycles(imports: Iterable[Import], commands: set[str]) -> set[frozenset[str]]:
    return package_cycles(replace(i, at_load=True) for i in imports if i.source not in commands)


def _check(found: set, known: set) -> None:
    assert not found - known, f"new: {sorted(map(str, found - known))}"
    assert not known - found, f"fixed, remove from the known list: {sorted(map(str, known - found))}"


def test_foundations_import_only_the_layers_below_them():
    assert not foundation_violations(IMPORTS)


def test_nothing_imports_the_console():
    _check(console_imports(IMPORTS), KNOWN_CONSOLE_IMPORTS)


def test_the_console_reads_stage_results_only_through_the_results_package():
    """Its reader is what keeps transcripts and redaction maps off the pages."""
    console = {name: path for name, path in FILES.items() if package(name) == "console"}
    found = {name: lines for name, path in console.items() if (lines := store_reads(path.read_text(encoding="utf-8")))}
    assert console and not found


def test_no_package_imports_another_packages_command():
    _check(command_imports(IMPORTS), KNOWN_COMMAND_IMPORTS)


def test_no_package_imports_another_packages_private_names():
    _check(private_imports(IMPORTS), KNOWN_PRIVATE_IMPORTS)


def test_stages_take_only_the_stage_interface_from_the_runtime():
    assert not stage_runtime_imports(IMPORTS, COMMANDS)


def test_stages_do_not_import_each_other():
    assert not stage_to_stage_imports(IMPORTS, COMMANDS)


def test_every_package_with_a_stage_handler_is_listed():
    handlers = {i.packages[0] for i in IMPORTS if i.target == STAGE_INTERFACE and i.name == "StageHandler"}
    assert handlers - {"runtime"} <= STAGES


def test_searching_procedures_doesnt_load_the_worker():
    """It did, through redaction when that was part of intake."""
    code = "import sys, cfr_v2.chc.search, cfr_v2.stores.build; print(*sorted(sys.modules))"
    env = os.environ | {"PYTHONPATH": str(SRC)}
    loaded = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert not {"cfr_v2.runtime", "cfr_v2.intake"} & set(loaded.split())


def test_packages_do_not_import_each_other_while_loading():
    _check(package_cycles(IMPORTS), KNOWN_CYCLES)


def test_packages_do_not_import_each_other_from_inside_functions():
    _check(hidden_cycles(IMPORTS, {name for name in FILES if name.endswith(".__main__")}), KNOWN_HIDDEN_CYCLES)


def test_the_console_checks_stores_without_the_engine():
    """It does on every page load; the engine brings numpy and the model clients."""
    code = "import sys, cfr_v2.stores, cfr_v2.stores.opening, cfr_v2.stores.manage; print(*sorted(sys.modules))"
    env = os.environ | {"PYTHONPATH": str(SRC)}
    loaded = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert not {"numpy", "cfr_v2.llm", "cfr_v2.stores.engine"} & set(loaded.split())


# The checks themselves, on code that breaks each rule


def _imports(source: str, code: str) -> list[Import]:
    modules = {"cfr_v2.console.cases", "cfr_v2.runtime", "cfr_v2.state.db", "cfr_v2.routing.__main__"}
    return list(imports_of(source, code, modules))


def test_the_source_was_read():
    assert len(IMPORTS) > 500
    assert set(FOUNDATIONS) <= (packages := {package(name) for name in FILES})
    assert STAGES <= packages


def test_every_way_of_importing_is_seen():
    for code in (
        "import cfr_v2.console.cases",
        "import cfr_v2.console.cases as c",
        "from cfr_v2.console import cases",
        "from cfr_v2.console.cases import cited",
        "from ..console import cases",
        "from ..console.cases import cited",
        "def f():\n    from cfr_v2.console.cases import cited",
        "try:\n    from cfr_v2.console.cases import cited\nexcept ImportError:\n    pass",
        "if TYPE_CHECKING:\n    from cfr_v2.console.cases import cited",
    ):
        assert console_imports(_imports("cfr_v2.intake.x", code)) == {"cfr_v2.intake.x -> cfr_v2.console.cases"}, code


def test_relative_imports_in_a_package_start_at_the_package():
    [found] = imports_of("cfr_v2.state", "from .db import Database", {"cfr_v2.state.db"}, is_package=True)
    assert (found.target, found.name) == ("cfr_v2.state.db", "Database")


def test_each_rule_catches_a_violation():
    assert foundation_violations(_imports("cfr_v2.contracts.x", "from cfr_v2.state.db import Database"))
    assert foundation_violations(_imports("cfr_v2.llm.x", "from cfr_v2 import runtime"))
    assert command_imports(_imports("cfr_v2.intake.x", "from cfr_v2.routing.__main__ import Metered"))
    assert private_imports(_imports("cfr_v2.intake.x", "from cfr_v2.state.db import _connect"))
    assert private_imports(_imports("cfr_v2.intake.x", "from cfr_v2.telemetry._state import meter"))


def test_stage_rules_catch_a_violation_but_leave_commands_and_shared_data():
    handler, command = "cfr_v2.selection.handler", "cfr_v2.selection.score"
    for code in ("from cfr_v2.runtime import start_runtime", "from cfr_v2.runtime.settings import RuntimeSettings"):
        assert stage_runtime_imports(_imports(handler, code), {command}), code
        assert not stage_runtime_imports(_imports(command, code), {command}), code
    for code in ("from cfr_v2.routing import make_routing_handler", "from ..routing.handler import PinnedRouting"):
        assert stage_to_stage_imports(_imports(handler, code), {command}), code
        assert not stage_to_stage_imports(_imports(command, code), {command}), code
    allowed = (
        "from cfr_v2.runtime.stages import StageInput\n"
        "from cfr_v2.routing.verticals import VerticalCatalog\n"
        "from .selector import select"
    )
    assert not stage_runtime_imports(_imports(handler, allowed), set())
    assert not stage_to_stage_imports(_imports(handler, allowed), set())


def test_a_loop_through_a_function_is_seen_but_not_one_through_a_command():
    there = _imports("cfr_v2.state.x", "from cfr_v2.runtime import start")
    back = _imports("cfr_v2.runtime.x", "def f():\n    from cfr_v2.state.db import Database")
    assert hidden_cycles(there + back, set()) == {frozenset({"state", "runtime"})}
    assert not hidden_cycles(there + back, {"cfr_v2.runtime.x"})


def test_a_store_read_is_seen():
    assert store_reads("def f(s):\n    return s.get(ref, classification=c, authorization=a)") == [2]
    assert not store_reads("{}.get(key, None)\nload_pinned(ref, store=s, authorization=a)")


def test_commands_are_known_by_their_main_guard():
    assert is_command('def main(): ...\nif __name__ == "__main__":\n    main()')
    assert not is_command("def main(): ...")


def test_rules_leave_a_package_free_inside_itself():
    own = _imports("cfr_v2.state.x", "from cfr_v2.state.db import _connect\nfrom .db import Database")
    assert not private_imports(own) and not foundation_violations(own)


def test_cycles_count_only_imports_made_while_loading():
    there = _imports("cfr_v2.state.x", "from cfr_v2.runtime import start")
    back = "from cfr_v2.state.db import Database"
    assert package_cycles(there + _imports("cfr_v2.runtime.x", back)) == {frozenset({"state", "runtime"})}
    for deferred in (f"def f():\n    {back}", f"if TYPE_CHECKING:\n    {back}"):
        assert not package_cycles(there + _imports("cfr_v2.runtime.x", deferred)), deferred
