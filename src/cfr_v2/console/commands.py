"""The command catalogue (LDR-0023 decision 2): every console action is one pipeline command.

A ``Command`` declares its form fields, what it will do (``effect``, shown before it starts),
and how the submitted values become the exact arguments the terminal would use. Nothing here
holds pipeline logic: the command does the work, and its log and files are the job's.

Files a command writes go to the job's ``outputs/``; uploads are saved to its ``inputs/``.
Paths on this machine (a PDF folder, the LightRAG store) are typed, relative to the repository,
because they are too large to upload. An earlier job's outputs can feed a later command (the
C02 trial's review files into the router trial).
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlencode

import yaml

from cfr_v2.registry.manifests import ReleaseRegistry

from . import formats

FieldKind = Literal[
    "text", "int", "float", "date", "check", "choice", "mode", "file", "files", "path", "lines", "job", "ref"
]
OTHER = "__other__"  # a ref field's "Another ref…" choice: the value is then typed in <name>_other


class FormError(ValueError):
    """A submitted value the command can't take; the message names the field and the fix."""


@dataclass(frozen=True)
class Context:
    """What a form needs from the console: where paths are relative to, the environment for
    defaults, and earlier jobs to choose from."""

    root: Path
    env: Mapping[str, str]
    done_jobs: Callable[[str], Sequence[Any]] = lambda command: ()  # finished, successful, newest first
    outputs: Callable[[str], Path] = lambda job_id: Path(job_id)  # a job's outputs/ folder
    running: Callable[[], Sequence[Any]] = lambda: ()  # jobs running now


Default = Any  # a value, or a callable taking the Context


@dataclass(frozen=True)
class Field:
    name: str
    label: str
    kind: FieldKind = "text"
    required: bool = False
    default: Default = None
    help: str | None = None
    choices: tuple[tuple[str, str], ...] | Callable[[Context], Sequence[tuple[str, str]]] = ()  # (value, label)
    minimum: float | None = None
    maximum: float | None = None
    accept: str | None = None  # file types, e.g. ".xlsx,.csv"
    must: Literal["dir", "file"] | None = None  # a path field: what must exist there
    source: str | None = None  # a job field: the command whose outputs it takes
    either: bool = False  # one of a pair the command needs exactly one of: not marked optional
    step: float | None = None  # a number field's step; ints step by 1
    when: tuple[str, ...] = ()  # shown only while the form's mode field has one of these values
    count: str | None = None  # a lines field: the live count's noun, e.g. "case number"
    per_line: bool = False  # a lines field whose values hold spaces (file names): one per line, as typed
    clearable: bool = False  # submitted empty it means none, not the default

    @property
    def stepper(self) -> bool:
        """Whether the form shows this field as a DLS Stepper: every number field does."""
        return self.kind in ("int", "float")

    def initial(self, ctx: Context) -> Any:
        return self.default(ctx) if callable(self.default) else self.default

    def options(self, ctx: Context) -> list[tuple[str, str]]:
        if self.kind == "job":
            return [(j.id, f"{j.title} ({formats.when(j.created_at)})") for j in ctx.done_jobs(self.source or "")]
        return list(self.choices(ctx) if callable(self.choices) else self.choices)

    def read(self, form: Mapping[str, Any]) -> Any:
        if self.kind == "ref" and form.get(self.name) == OTHER:
            return form.get(f"{self.name}_other")
        if self.kind == "files":
            getlist = getattr(form, "getlist", None)
            return getlist(self.name) if getlist else form.get(self.name) or []
        return form.get(self.name)

    def parse(self, raw: Any, ctx: Context) -> Any:  # noqa: C901
        """The submitted value, checked and converted; the default (or None) when left empty."""
        if self.kind == "check":
            return raw in ("on", "true", "1", True)
        if self.kind == "file":
            present = raw is not None and getattr(raw, "filename", "")
            if not present and self.required:
                raise FormError(f"{self.label}: choose a file.")
            return raw if present else None
        if self.kind == "files":
            uploads = [u for u in (raw if isinstance(raw, list | tuple) else [raw]) if getattr(u, "filename", "")]
            if not uploads and self.required:
                raise FormError(f"{self.label}: choose at least one file.")
            return uploads
        text = "" if raw is None else str(raw).strip()
        if not text and raw is not None and self.clearable:
            return None
        if not text:
            text = "" if (initial := self.initial(ctx)) is None else str(initial)
        if not text:
            if self.required:
                raise FormError(f"{self.label}: required.")
            return () if self.kind == "lines" else None
        match self.kind:
            case "int" | "float":
                return self._number(text)
            case "date":
                try:
                    return date.fromisoformat(text)
                except ValueError:
                    raise FormError(f"{self.label}: a date as YYYY-MM-DD.") from None
            case "lines":
                split = text.splitlines() if self.per_line else re.split(r"[\s,;]+", text)
                return tuple(dict.fromkeys(v.strip() for v in split if v.strip()))
            case "path":
                return self._path(text, ctx)
            case "job":
                if text not in {value for value, _ in self.options(ctx)}:
                    raise FormError(f"{self.label}: choose one of the finished jobs.")
                return ctx.outputs(text)
            case "choice" | "mode":
                if text not in {value for value, _ in self.options(ctx)}:
                    raise FormError(f"{self.label}: choose one of the options.")
            case "ref":
                if not re.fullmatch(r"sha256:[A-Za-z0-9]+", text):
                    raise FormError(f"{self.label}: a ref such as sha256:…, or one of the choices.")
        return text

    def _number(self, text: str) -> float | int:
        try:
            value: float | int = int(text) if self.kind == "int" else float(text)
        except ValueError:
            raise FormError(
                f"{self.label}: {'a whole number' if self.kind == 'int' else 'a number'}, please."
            ) from None
        if self.minimum is not None and value < self.minimum:
            raise FormError(f"{self.label}: at least {self.minimum:g}.")
        if self.maximum is not None and value > self.maximum:
            raise FormError(f"{self.label}: at most {self.maximum:g}.")
        return value

    def _path(self, text: str, ctx: Context) -> Path:
        path = (ctx.root / Path(text).expanduser()).resolve()
        if self.must == "dir" and not path.is_dir():
            raise FormError(f"{self.label}: no folder at {text}.")
        if self.must == "file" and not path.is_file():
            raise FormError(f"{self.label}: no file at {text}.")
        return path


Values = Mapping[str, Any]


# What a command does, as the same few words everywhere (LDR-0025 step 4).
TAGS = {
    "changes nothing": "Reads only; writes nothing but its own job folder",
    "writes the database": "Writes to the state or stores database, or the artifact store",
    "changes repository files": "Changes files under registry/: review with git diff, then commit",
    "calls gpt-5": "Spends model calls on the gateway",
    "long-running": "Runs for hours, or until stopped",
    "keep output local": "Its files hold case or procedure text: keep them on this machine",
    "deletes files": "Deletes files on this machine for good",
    "deletes data": "Deletes rows from the state or stores database for good",
}


@dataclass(frozen=True)
class Estimate:
    """Model calls, before starting: ``text`` with ``{n}`` and ``{calls}``; with ``field``, the
    page recomputes it as that field changes (``calls = n × per``)."""

    text: str
    n: int
    per: float
    field: str | None = None

    @property
    def calls(self) -> int:
        return round(self.n * self.per)

    def render(self) -> str:
        return self.text.format(n=f"{self.n:,}", calls=f"{self.calls:,}")


@dataclass(frozen=True)
class Next:
    """A step that usually follows a finished job: another command's form, filled in from the job
    (``values``), or a page (``page``)."""

    label: str
    command: str | None = None
    values: Callable[[Any], Mapping[str, str]] = lambda job: {}
    page: Callable[[Any], str] | None = None
    when: Callable[[Any], bool] = field(default=lambda job: job.status.value == "done")

    def href(self, job: Any) -> str:
        if self.page is not None:
            return self.page(job)
        target = BY_ID[self.command or ""]
        query = urlencode({"fill": target.id, "from": job.id, **self.values(job)})
        return f"{target.page}?{query}#{target.id}"


@dataclass(frozen=True)
class Command:
    id: str  # "<area>.<name>"
    area: str  # the rail area it lives in
    title: str
    effect: str  # what happens, before it does: model calls, writes, scale, what to keep local
    module: str  # python -m <module>
    args: Callable[[Values, Path], Sequence[str]]  # values and the job folder → arguments
    fields: tuple[Field, ...] = ()
    job_title: Callable[[Values], str] | None = None
    summarize: Callable[[Path, int], str | None] | None = None
    check: Callable[[Values, Context], None] | None = None  # rules across fields; raises FormError
    long_running: bool = False  # runs until stopped (a worker)
    action: str = "Start"  # the button: names what it does
    next: tuple[Next, ...] = ()  # what usually follows a finished job of this command
    tags: tuple[str, ...] = ()  # from TAGS
    estimate: Callable[[Context], Estimate | None] | None = None  # model calls, when they can be counted
    group: str | None = None  # a tab within the area: the evaluation stage (LDR-0042)
    # A DLS Notification above the form, for what must be read before starting: (tone, title, text)
    warning: tuple[str, str, str] | None = None
    # Started from its own page (a selection on Cases, say), which posts here: not /commands/<id>
    posts_to: str | None = None

    @property
    def page(self) -> str:
        """The page its form is on."""
        return f"/{self.area}/{self.group}" if self.group else f"/{self.area}"

    def next_links(self, job: Any) -> list[tuple[str, str]]:
        """``(label, href)`` for each next step that applies to ``job``."""
        return [(n.label, n.href(job)) for n in self.next if n.when(job)]

    def parse(self, form: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
        values, problems = {}, []
        for f in self.fields:
            try:
                values[f.name] = f.parse(f.read(form), ctx)
            except FormError as exc:
                problems.append(str(exc))
        if not problems and self.check is not None:
            try:
                self.check(values, ctx)
            except FormError as exc:
                problems.append(str(exc))
        if problems:
            raise FormError(" ".join(problems))
        return values

    def argv(self, values: Values, folder: Path) -> list[str]:
        return [sys.executable, "-m", self.module, *self.args(values, folder)]

    def describe(self, values: Values) -> str:
        return self.job_title(values) if self.job_title else self.title


def save_upload(upload: Any, folder: Path) -> Path:
    """An uploaded file into the job's ``inputs/``, under its own base name only."""
    name = Path(getattr(upload, "filename", "") or "upload").name or "upload"
    path = folder / "inputs" / name
    with path.open("wb") as out:
        shutil.copyfileobj(upload.file, out)
    return path


# --- summaries: one line for the journal, from what the command printed or wrote ---------------


def _log(folder: Path) -> str:
    return (folder / "log.txt").read_text(encoding="utf-8", errors="replace")


def _copy_log_to(name: str) -> Callable[[Path, int], str | None]:
    def summarize(folder: Path, code: int) -> str | None:
        if code == 0:
            shutil.copyfile(folder / "log.txt", folder / "outputs" / name)
            return name
        return None

    return summarize


def _printed(pattern: str) -> Callable[[Path, int], str | None]:
    """The last match of ``pattern``'s first group in the log (multiline)."""

    def summarize(folder: Path, code: int) -> str | None:
        found = re.findall(pattern, _log(folder), flags=re.MULTILINE)
        return found[-1].strip() if found else None

    return summarize


def _wrote(subdir: str, noun: str) -> Callable[[Path, int], str | None]:
    def summarize(folder: Path, code: int) -> str | None:
        base = folder / "outputs" / subdir
        count = sum(1 for p in base.rglob("*") if p.is_file()) if base.is_dir() else 0
        return f"{count} {noun}{'' if count == 1 else 's'}" if count else None

    return summarize


def _intake_counts(folder: Path, code: int) -> str | None:
    """The summary JSON intake prints last: ``3 accepted, 0 duplicate``."""
    found = re.findall(r"\{[^{}]*\"manifest_ref\"[^{}]*\}", _log(folder), flags=re.DOTALL)
    if not found:
        return None
    counts = json.loads(found[-1])
    parts = [f"{counts.get('ACCEPTED', 0)} accepted", f"{counts.get('DUPLICATE', 0)} duplicate"]
    for key in ("REJECTED", "FAILED"):
        if counts.get(key):
            parts.append(f"{counts[key]} {key.lower()}")
    if "not_returned" in counts:
        parts.append(f"{counts['not_returned']} not returned")
    return ", ".join(parts)


# --- defaults and choices read from this machine -------------------------------------------------

VERTICALS_DOCUMENT = "config/verticals/knowledge_document.txt"


@dataclass(frozen=True)
class SnapshotKind:
    """What the Stores tabs need of a kind of snapshot: procedures, or CHC articles (LDR-0050)."""

    key: str  # the store kind and the tab
    taken: str  # the command that takes a snapshot
    added: str  # the command that adds to one
    pin: str  # the release manifest's field
    noun: str  # what a store holds a document per


PROCEDURE_SNAPSHOTS = SnapshotKind(
    "procedures", "procedures.snapshot", "procedures.add", "procedure_snapshot", "procedures"
)
CHC_SNAPSHOTS = SnapshotKind("chc", "chc.snapshot", "chc.add", "chc_snapshot", "articles")


def _pinned_snapshot(ctx: Context, kind: SnapshotKind) -> str | None:
    """The snapshot the current release (``CFR_RELEASE_ID``) pins for ``kind``."""
    try:
        manifest = ReleaseRegistry(ctx.root / "registry").load(ctx.env.get("CFR_RELEASE_ID", ""))
    except (OSError, ValueError, yaml.YAMLError):  # no such release, or a broken file: no default
        return None
    return getattr(manifest, kind.pin)


def _release_snapshot(ctx: Context) -> str | None:
    """The procedure snapshot the current release pins: the one the worker searches."""
    return _pinned_snapshot(ctx, PROCEDURE_SNAPSHOTS)


def _made(ctx: Context, *command_ids: str) -> str | None:
    for command in command_ids:
        for job in ctx.done_jobs(command):
            if job.summary and job.summary.startswith("sha256:"):
                return job.summary
    return None


def _latest(kind: SnapshotKind) -> Callable[[Context], str | None]:
    """For a build: the newest snapshot taken here, else the release's."""
    return lambda ctx: _made(ctx, kind.taken) or _pinned_snapshot(ctx, kind)


def _newest(kind: SnapshotKind) -> Callable[[Context], str | None]:
    """For an append: the newest snapshot added to or taken here, else the release's."""
    return lambda ctx: _made(ctx, kind.added, kind.taken) or _pinned_snapshot(ctx, kind)


def _released(kind: SnapshotKind) -> Callable[[Context], str | None]:
    return lambda ctx: _pinned_snapshot(ctx, kind)


_latest_snapshot = _latest(PROCEDURE_SNAPSHOTS)
_newest_snapshot = _newest(PROCEDURE_SNAPSHOTS)


def store_records(ctx: Context) -> list[Any]:
    """The stores in Postgres (LDR-0049), with their counts; none when the stores database can't be read."""
    from cfr_v2.state import Database
    from cfr_v2.stores import stores_url
    from cfr_v2.stores.manage import summaries

    try:
        db = Database(stores_url(ctx.env), max_connections=1)
    except Exception:  # noqa: BLE001 - no driver, a bad URL: the forms say no store
        return []
    try:
        return summaries(db)
    except Exception:  # noqa: BLE001 - not running or not set up: the Stores tab says which
        return []
    finally:
        db.close()


def _store_of(ref: str, ctx: Context, kind: SnapshotKind = PROCEDURE_SNAPSHOTS) -> Any:
    """The record of the snapshot's store, or None."""
    return next(
        (s.record for s in store_records(ctx) if s.record.kind.value == kind.key and s.record.holds == ref), None
    )


def snapshots_of(kind: SnapshotKind) -> Callable[[Context], list[tuple[str, str]]]:
    """Snapshots of ``kind`` the console knows: from snapshot jobs, release pins and the stores in
    Postgres, each labelled with where it was seen and its store's state."""

    def choices(ctx: Context) -> list[tuple[str, str]]:
        seen: dict[str, list[str]] = {}
        for command, verb in ((kind.taken, "taken"), (kind.added, "added to")):
            for job in ctx.done_jobs(command):
                if job.summary and job.summary.startswith("sha256:"):
                    seen.setdefault(job.summary, []).append(f"{verb} {formats.when(job.created_at)}")
        for path in sorted((ctx.root / "registry" / "releases").glob("*.yaml"), reverse=True):
            try:
                pinned = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get(kind.pin)
            except (OSError, yaml.YAMLError, AttributeError):
                continue
            if isinstance(pinned, str) and pinned.startswith("sha256:"):
                seen.setdefault(pinned, []).append(f"pinned by {path.stem}")
        states = {s.record.holds: s.record.state for s in store_records(ctx) if s.record.kind.value == kind.key}
        for ref in states:
            if ref.startswith("sha256:"):  # a copied store holds a label, not a snapshot
                seen.setdefault(ref, [])
        found = []
        for ref, where in seen.items():
            word = f"store {states[ref]}" if ref in states else "no store"
            found.append((ref, " · ".join([f"{ref.removeprefix('sha256:')[:12]}…", *where, word])))
        return found

    return choices


known_snapshots = snapshots_of(PROCEDURE_SNAPSHOTS)
known_chc_snapshots = snapshots_of(CHC_SNAPSHOTS)


RERUN_STAGES = (  # the stages a run can be re-run from, in order (LDR-0045): intake isn't one
    ("c02.pass1", "Pass 1"),
    ("c02.pass2", "Pass 2"),
    ("c03.primary_selection", "Selection"),
    ("c04.routing", "Routing"),
    ("c05.verification", "Verification"),
    ("c05.planning", "Planning"),
)
RUNS_FILE = "runs.txt"  # the selected runs' ids, in a Cases action job's inputs/
CASE_ACTIONS = (  # what the Cases page's selection bar offers, in order: (command, its button)
    ("cases.rerun", "Re-run from…"),
    ("cases.retire", "Retire…"),
    ("cases.restore", "Restore…"),
    ("cases.purge", "Purge…"),
)


def known_verticals(ctx: Context) -> list[tuple[str, str]]:
    """Knowledge documents the console knows: published from here, or pinned by a release."""
    seen: dict[str, list[str]] = {}
    for job in ctx.done_jobs("routing.publish"):
        if job.summary and job.summary.startswith("sha256:"):
            seen.setdefault(job.summary, []).append(f"published {formats.when(job.created_at)}")
    for path in sorted((ctx.root / "registry" / "releases").glob("*.yaml"), reverse=True):
        try:
            pinned = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("routing_verticals")
        except (OSError, yaml.YAMLError, AttributeError):
            continue
        if isinstance(pinned, str) and pinned.startswith("sha256:"):
            seen.setdefault(pinned, []).append(f"pinned by {path.stem}")
    return [(ref, " · ".join([f"{ref.removeprefix('sha256:')[:12]}…", *where])) for ref, where in seen.items()]


def _build_estimate(ctx: Context) -> Estimate | None:
    """The newest snapshot's sections, from its job's summary lines, at about three calls each."""
    for job in ctx.done_jobs("procedures.snapshot"):
        try:
            log = (ctx.outputs(job.id).parent / "log.txt").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if match := re.search(r"^current: [\d,]+ pages; ([\d,]+) sections", log, re.MULTILINE):
            sections = int(match.group(1).replace(",", ""))
            return Estimate(
                "About {calls} gpt-5 calls for the newest snapshot: {n} sections, about 3 each.", sections, 3
            )
    return None


# --- prompt optimization (LDR-0027) --------------------------------------------------------------


def _prompts(ctx: Context) -> list[tuple[str, str]]:
    from cfr_v2.optimize.prompts import PROMPTS

    return [(p.prompt_id, f"{p.title} ({p.source_version()})") for p in PROMPTS]


def _gold_prompts(ctx: Context) -> list[tuple[str, str]]:
    """The prompts with a gold workbook of their own to fill (Pass 1); the rest are labelled by their review."""
    from cfr_v2.optimize.specs import SPECS

    return [(i, t) for i, t in _prompts(ctx) if hasattr(SPECS.get(i), "template")]


def _prompt_title(prompt_id: str) -> str:
    from cfr_v2.optimize.prompts import BY_ID

    return BY_ID[prompt_id].title if prompt_id in BY_ID else prompt_id


def gold_set(outputs: Path) -> tuple[str, list[Path]]:
    """A check job's prompt and the workbooks it was given (its ``inputs/``), from its outputs folder."""
    folder = outputs.parent
    try:
        form = json.loads((folder / "job.json").read_text(encoding="utf-8")).get("form") or {}
    except (OSError, ValueError):
        form = {}
    inputs = folder / "inputs"
    return form.get("prompt", ""), sorted(p for p in inputs.iterdir() if p.is_file()) if inputs.is_dir() else []


def _same_prompt(values: Values, ctx: Context) -> None:
    prompt, files = gold_set(values["gold"])
    if prompt != values["prompt"]:
        raise FormError(
            f"Gold set: it was checked for {_prompt_title(prompt)}, not {_prompt_title(values['prompt'])}. "
            "Choose one of this prompt's, or check its workbooks first."
        )
    if not files:
        raise FormError("Gold set: its workbooks are no longer there (the job was deleted). Check them again.")


def _check_summary(folder: Path, code: int) -> str | None:
    log = _log(folder)
    examples = re.findall(r"^(\d+ examples: .*)$", log, flags=re.MULTILINE)
    problems = re.findall(r"^(\d+) problems$", log, flags=re.MULTILINE)
    if not examples:
        return None
    return examples[-1] + (f"; {problems[-1]} problems" if problems else "")


def _run_summary(folder: Path, code: int) -> str | None:
    from cfr_v2.optimize.report import Report

    path = folder / "outputs" / "run" / "report.json"
    if not path.is_file():
        return None
    report = Report.from_json(path.read_text(encoding="utf-8"))
    if report.stopped and not report.candidate:
        return "stopped: " + report.stopped
    if not report.candidate:
        return None
    mean, low, high = report.difference
    before = sum(report.baseline.values()) / len(report.baseline)
    verdict = "better: patch ready" if report.better else "not better"
    return f"{before:.3f} → {before + mean:.3f} ({mean:+.3f}; 95% {low:+.3f} to {high:+.3f}); {verdict}"


def _gold_args(values: Values) -> list[str]:
    prompt, files = gold_set(values["gold"])
    return [prompt, *map(str, files)]


METHODS = (
    ("gepa", "GEPA: learns from what went wrong (recommended)"),
    ("miprov2", "MIPROv2: searches proposed instructions"),
    ("copro", "COPRO: cheapest, a reference point"),
)
BUDGETS = (("light", "Light"), ("medium", "Medium"), ("heavy", "Heavy"))


def _ref_after(job: Any, word: str) -> str:
    """The argument after ``word`` in a job's command line (e.g. the snapshot after build)."""
    argv = list(job.argv)
    return argv[argv.index(word) + 1] if word in argv[:-1] else ""


def _registry(kind: str) -> Callable[[Context], list[tuple[str, str]]]:
    def choices(ctx: Context) -> list[tuple[str, str]]:
        return [(p.stem, p.stem) for p in sorted((ctx.root / "registry" / kind).glob("*.yaml"))]

    return choices


def _one_of(*names: str, message: str) -> Callable[[Values, Context], None]:
    def check(values: Values, ctx: Context) -> None:
        if sum(bool(values.get(n)) for n in names) != 1:
            raise FormError(message)

    return check


def _all(*checks: Callable[[Values, Context], None]) -> Callable[[Values, Context], None]:
    def check(values: Values, ctx: Context) -> None:
        for one in checks:
            one(values, ctx)

    return check


def _window(values: Values, ctx: Context) -> None:
    if values["end_date"] < values["start_date"]:
        raise FormError("To: on or after From.")


def _out(folder: Path, name: str) -> str:
    return str(folder / "outputs" / name)


def _flag(on: Any, *args: str) -> list[str]:
    return list(args) if on else []


def _releases(ctx: Context) -> list[tuple[str, str]]:
    """The release files in ``registry/releases``, by id."""
    return [(p.stem, p.stem) for p in sorted((ctx.root / "registry" / "releases").glob("*.yaml"))]


def _opt(name: str, value: Any) -> list[str]:
    return [] if value in (None, "", ()) else [name, str(value)]


# --- evaluation by stage (LDR-0042) ----------------------------------------------------------------

# key, title, what its workbook holds (one row per ...), the headline metric's name
REVIEWED = (
    (
        "intake",
        "Intake (C01)",
        "one row per case, with the first 1,500 characters of its redacted transcript",
        "Right call",
    ),
    (
        "pass1",
        "Pass 1 (C02)",
        "one row per allegation, request and agent statement, with every quote it came from",
        "Allegation precision",
    ),
    (
        "pass2",
        "Pass 2 (C02)",
        "one row per claim, with its allegations, account and event window",
        "Claim precision",
    ),
    (
        "selection",
        "Selection (C03)",
        "one row per case, with its claims in the order raised and C03's answer",
        "Top-1 accuracy",
    ),
    (
        "routing",
        "Routing (C04)",
        "one row per claim, with its vertical, reasoning and the procedure sections it relied on",
        "Correct vertical",
    ),
    (
        "verification",
        "Verification (C05)",
        "one row per verification point, with its question, sources, services and sections, and one per claim",
        "Useful points",
    ),
    (
        "retrieval",
        "Retrieval (C07)",
        "one row per verification point and store searched, with the query and the passages it found",
        "Relevant hits",
    ),
    (
        "coverage",
        "Coverage (C08)",
        "one row per guidance question, with the sections found, C08's outcome and the words it quoted",
        "C08 right",
    ),
)
WHICH = (("all", "All cases"), ("sample", "Random sample"), ("chosen", "Chosen cases"))
CASES_MIN, CASES_MAX = 10, 500


def _which(values: Values, ctx: Context) -> None:
    """The case fields that go with the chosen mode (the others are ignored)."""
    if values["admitted_from"] and values["admitted_to"] and values["admitted_to"] < values["admitted_from"]:
        raise FormError("Admitted to: on or after Admitted from.")
    if values["which"] != "chosen":
        return
    listed, file = values["case_nos"], values["cases_file"]
    if bool(listed) == bool(file):
        raise FormError("Chosen cases: type the case numbers or choose a file, not both.")
    if listed and not CASES_MIN <= len(listed) <= CASES_MAX:
        raise FormError(f"Case numbers: {len(listed)} given; between {CASES_MIN} and {CASES_MAX}, please.")


def _review_commands(key: str, title: str, holds: str, headline: str) -> tuple[Command, Command]:
    def export_args(v: Values, folder: Path) -> list[str]:
        which = v["which"]
        cases = (
            ["--sample", str(v["sample"]), *_opt("--seed", v["seed"])]
            if which == "sample"
            else [a for c in v["case_nos"] for a in ("--case-no", c)] + _opt("--cases-file", v["cases_file"])
            if which == "chosen"
            else []
        )
        name = f"{key}_review_{v['release']}_{date.today().isoformat()}.xlsx"
        return [
            "export", key, "--release", v["release"],
            *_opt("--admitted-from", v["admitted_from"]), *_opt("--admitted-to", v["admitted_to"]),
            *cases, "--out", _out(folder, name),
        ]  # fmt: skip

    def export_title(v: Values) -> str:
        which = {"all": "all cases", "sample": f"{v['sample']} at random", "chosen": "chosen cases"}[v["which"]]
        return f"{title} review · {v['release']} · {which}"

    export = Command(
        id=f"evaluation.{key}_export",
        area="evaluation",
        group=key,
        title="Export for review",
        effect=f"Writes a workbook of {title}'s stored results, {holds}, then empty columns for the reviewer "
        "with dropdowns. Reads stored results only, so it's safe while a worker runs. The workbook holds text "
        f"from cases. {KEEP_LOCAL}",
        module="cfr_v2.evaluation",
        fields=(
            Field(
                "release",
                "Release",
                "choice",
                required=True,
                default=lambda ctx: ctx.env.get("CFR_RELEASE_ID"),
                choices=_releases,
            ),
            Field("admitted_from", "Admitted from", "date", help="The first admission day to include."),
            Field("admitted_to", "Admitted to", "date", help="The last one, included."),
            Field("which", "Cases", "mode", required=True, default="all", choices=WHICH),
            Field(
                "sample",
                "How many",
                "int",
                required=True,
                default=100,
                minimum=CASES_MIN,
                maximum=CASES_MAX,
                step=10,
                when=("sample",),
            ),
            Field(
                "seed",
                "Seed",
                "text",
                help="The same seed picks the same cases again. Left empty, one is made up and recorded in the workbook.",
                when=("sample",),
            ),
            Field(
                "case_nos",
                "Case numbers",
                "lines",
                help=f"One per line, or separated by commas or spaces. {CASES_MIN} to {CASES_MAX}.",
                when=("chosen",),
                count="case number",
                either=True,
            ),
            Field(
                "cases_file",
                "Or a file of them",
                "file",
                accept=".txt,.csv",
                help="A .txt or .csv of case numbers.",
                when=("chosen",),
                either=True,
            ),
        ),
        args=export_args,
        check=_which,
        job_title=export_title,
        summarize=_printed(r"^([\d,]+ cases exported, [\d,]+ rows)"),
        action="Write the workbook",
        tags=("changes nothing", "keep output local"),
    )
    score = Command(
        id=f"evaluation.{key}_score",
        area="evaluation",
        group=key,
        title="Upload and score",
        effect=f"Reads a reviewed {title} workbook and computes the stage's metrics: {headline.lower()} and the rest, "
        "each with how many rows it counts and a 95% range. Rows whose results were edited, or whose answers aren't "
        "one of the choices, are left out and named. Writes the metrics as JSON (counts only) and as a workbook that "
        "also holds the reviewers' notes.",
        module="cfr_v2.evaluation",
        fields=(Field("workbook", "Reviewed workbook", "file", required=True, accept=".xlsx"),),
        args=lambda v, folder: ["score", key, str(v["workbook"]), "--out-dir", str(folder / "outputs")],
        job_title=lambda v: f"{title} score · {Path(getattr(v['workbook'], 'filename', '') or v['workbook']).name}",
        summarize=_printed(rf"^({re.escape(headline)} .*)$"),
        action="Score the review",
        tags=("changes nothing",),
    )
    return export, score


ALLOW_INCOMPATIBLE = Field(
    "allow_incompatible",
    "Allow a release that doesn't match this code",
    "check",
    help="Only when you know why the stage versions differ.",
)
KEEP_LOCAL = "Keep them on this machine and delete this job once reviewed."

# --- Stores (LDR-0049): a tab per kind; the stores are LightRAG workspaces in Postgres ------------------


def _store_check(
    *, building: bool = False, kind: SnapshotKind = PROCEDURE_SNAPSHOTS
) -> Callable[[Values, Context], None]:
    """The snapshot's store must be complete (a search); a build may start it or resume it."""

    def check(values: Values, ctx: Context) -> None:
        record = _store_of(values["snapshot"], ctx, kind)
        if building:
            if record is not None and record.state.value != "building":
                raise FormError(f"Snapshot: its store, {record.name}, is {record.state}. A build makes a new one only.")
            return
        if record is None:
            raise FormError("Snapshot: it has no store. Build it, or append it to an earlier one, first.")
        if record.state.value != "complete":
            raise FormError(f"Snapshot: its store, {record.name}, is {record.state}: finish it first.")

    return check


def _append_check_of(kind: SnapshotKind) -> Callable[[Values, Context], None]:
    def check(values: Values, ctx: Context) -> None:
        earlier, later = values["from_ref"], values["snapshot"]
        if earlier == later:
            raise FormError("Later snapshot: that's the earlier one. Choose a later snapshot.")
        source = _store_of(earlier, ctx, kind)
        if source is None or source.state.value != "complete":
            raise FormError("Earlier snapshot: its store isn't complete. Build it first.")
        target = _store_of(later, ctx, kind)
        if target is not None and target.state.value == "complete":
            raise FormError(f"Later snapshot: its store, {target.name}, is complete already.")
        if target is not None and target.lineage.get("copied_from") != source.name:
            raise FormError(f"Later snapshot: its store, {target.name}, wasn't started from this earlier store.")

    return check


_append_check = _append_check_of(PROCEDURE_SNAPSHOTS)


def _deletable(kind: str) -> Callable[[Context], list[tuple[str, str]]]:
    """Stores of ``kind`` no release in the registry pins."""

    def choices(ctx: Context) -> list[tuple[str, str]]:
        from cfr_v2.stores.manage import pinned_by, registry_releases

        releases = registry_releases(ctx.root / "registry")
        return [
            (s.record.name, f"{s.record.name} · {s.record.state} · {s.documents:,} documents")
            for s in store_records(ctx)
            if s.record.kind.value == kind and not pinned_by(s.record, releases)
        ]

    return choices


STORE_WRITERS = ("system.worker", "stores.build", "stores.append", "stores.build_chc", "stores.append_chc")


def _delete_check(values: Values, ctx: Context) -> None:
    if not values["confirm"]:
        raise FormError(f"Tick “Delete {values['store']} for good” to delete it.")
    for job in ctx.running():
        if job.command in STORE_WRITERS:
            raise FormError(f"{job.title} is running: wait for it to end, then delete the store.")


def _append_estimate_of(command_id: str, noun: str) -> Callable[[Context], Estimate | None]:
    """From the newest plan: about three calls per section of the documents to insert."""

    def estimate(ctx: Context) -> Estimate | None:
        for job in ctx.done_jobs(command_id):
            if job.summary and (match := re.match(r"([\d,]+) new · [\d,]+ gone · ([\d,]+) changed", job.summary)):
                inserting = int(match.group(1).replace(",", "")) + int(match.group(2).replace(",", ""))
                return Estimate(
                    f"About 3 gpt-5 calls per section of the {{n}} {noun} the last plan inserts; deletes make few.",
                    inserting,
                    0,
                )
        return None

    return estimate


_append_estimate = _append_estimate_of("stores.append", "procedures")


def _delete_command(kind: str, tab: str) -> Command:
    return Command(
        id=f"stores.delete_{kind}",
        area="stores",
        group=kind,
        title="Delete a store",
        effect=f"Deletes a {tab} store from Postgres for good: its LightRAG rows and its record. Only stores no "
        "release pins are offered.",
        module="cfr_v2.stores",
        fields=(
            Field("store", "Store", "choice", required=True, choices=_deletable(kind)),
            Field("confirm", "Delete it for good", "check"),
        ),
        check=_delete_check,
        args=lambda v, folder: ["delete", v["store"], "--yes"],
        job_title=lambda v: f"Delete · {v['store']}",
        summarize=_printed(r"^deleted (.+)$"),
        action="Delete",
        tags=("deletes data",),
        warning=(
            "critical",
            "Deleting a store can't be undone.",
            "Building it again takes hours of model calls. Delete only a store you won't go back to.",
        ),
    )


def _store_commands(kind: SnapshotKind, *, suffix: str, search_module: str, hit: str) -> tuple[Command, ...]:
    """Build, append and search for a kind's stores: ``stores.build`` and so on for procedures,
    ``stores.build_chc`` for CHC (LDR-0050)."""
    known = snapshots_of(kind)
    noun, one = kind.noun, kind.noun.removesuffix("s")
    build_id, append_id, search_id = f"stores.build{suffix}", f"stores.append{suffix}", f"stores.search{suffix}"
    procedures = kind is PROCEDURE_SNAPSHOTS
    pin = "snapshot" if procedures else kind.pin  # what the release form is told to fill in
    release = (
        Next(
            "Make a release with this snapshot",
            page=lambda job: f"/releases?{urlencode({pin: (job.form or {}).get('snapshot', '')})}#new-release",
            when=lambda job: job.status.value == "done" and "--plan" not in job.argv,
        ),
    )
    build = Command(
        id=build_id,
        area="stores",
        group=kind.key,
        title="Build a store",
        effect=f"Builds a snapshot's store in Postgres, a document per {one} and a chunk per section: about three "
        "gpt-5 calls per section, hours for a full set. It resumes when run again, and is complete only when every "
        f"{one} is in. Stop finishes the batch in progress first.",
        module="cfr_v2.stores",
        fields=(
            Field("snapshot", "Snapshot", "ref", required=True, default=_latest(kind), choices=known),
            Field("concurrency", "Model calls at once", "int", required=True, default=16, minimum=1, maximum=64),
        ),
        check=_store_check(building=True, kind=kind),
        args=lambda v, folder: ["build", v["snapshot"], "--concurrency", str(v["concurrency"])],
        job_title=lambda v: f"Build · {v['snapshot'][:19]}…",
        summarize=_printed(rf"^(\d+ of \d+ {noun} processed, \d+ failed)"),
        action="Build",
        next=(
            Next(
                "Make a release with this snapshot",
                page=lambda job: f"/releases?{urlencode({pin: _ref_after(job, 'build')})}#new-release",
            ),
            Next("Try a search", search_id, lambda job: {"snapshot": _ref_after(job, "build")}),
        ),
        tags=("calls gpt-5", "long-running"),
        estimate=_build_estimate if procedures else None,
    )
    append = Command(
        id=append_id,
        area="stores",
        group=kind.key,
        title="Append a later snapshot",
        effect="Makes the later snapshot's store from the earlier one's: a copy inside Postgres (no model calls), "
        f"then only the difference: {noun} gone or changed are deleted, new and changed ones inserted (about "
        "three gpt-5 calls per section). The earlier store isn't touched, so releases pinning it keep working. "
        "Plan first: the counts, with nothing written.",
        module="cfr_v2.stores",
        fields=(
            Field(
                "from_ref",
                "Earlier snapshot",
                "ref",
                required=True,
                default=_released(kind),
                choices=known,
                help="Its store must be complete. It stays as it is.",
            ),
            Field("snapshot", "Later snapshot", "ref", required=True, default=_newest(kind), choices=known),
            Field("plan", "Plan only", "check", default=True, help="The counts: new, gone, changed, unchanged."),
            Field("concurrency", "Model calls at once", "int", required=True, default=16, minimum=1, maximum=64),
        ),
        check=_append_check_of(kind),
        args=lambda v, folder: [
            "append",
            v["snapshot"],
            "--from",
            v["from_ref"],
            *_flag(v["plan"], "--plan"),
            "--concurrency",
            str(v["concurrency"]),
        ],
        job_title=lambda v: f"Append · {v['snapshot'][:19]}…" + (" · plan" if v["plan"] else ""),
        summarize=_printed(r"^(?:from \S+: )?([\d,]+ new · [\d,]+ gone · [\d,]+ changed · [\d,]+ unchanged)"),
        action="Start",
        next=(
            Next(
                "Append them",
                append_id,
                lambda job: {k: v for k, v in (job.form or {}).items() if k != "plan"},
                when=lambda job: job.status.value == "done" and "--plan" in job.argv,
            ),
            Next(
                "Try a search",
                search_id,
                lambda job: {"snapshot": (job.form or {}).get("snapshot", "")},
                when=lambda job: job.status.value == "done" and "--plan" not in job.argv,
            ),
            *release,
        ),
        tags=("calls gpt-5", "long-running"),
        estimate=_append_estimate_of(append_id, noun),
    )
    search = Command(
        id=search_id,
        area="stores",
        group=kind.key,
        title="Try a search",
        effect=f"Searches a snapshot's store as {'the router does' if procedures else 'C07 does'} (one gpt-5 call for "
        f"keywords), and prints each hit's {hit}, and the passages if asked. {KEEP_LOCAL}",
        module=search_module,
        fields=(
            Field("query", "Query", required=True),
            Field("snapshot", "Snapshot", "ref", required=True, default=_released(kind), choices=known),
            Field("limit", "Results", "int", required=True, default=8, minimum=1, maximum=50),
            Field("text", "Show the passages", "check"),
        ),
        args=lambda v, folder: [
            "search",
            v["snapshot"],
            v["query"],
            "--limit",
            str(v["limit"]),
            *_flag(v["text"], "--text"),
        ],
        job_title=lambda v: "Search",
        check=_store_check(kind=kind),
        action="Search",
        tags=("calls gpt-5", "keep output local"),
    )
    return build, append, search


STORE_COMMANDS: tuple[Command, ...] = (
    *_store_commands(PROCEDURE_SNAPSHOTS, suffix="", search_module="cfr_v2.procedures", hit="procedure and section"),
    _delete_command("procedures", "procedures"),
)
CHC_STORE_COMMANDS: tuple[Command, ...] = (
    *_store_commands(CHC_SNAPSHOTS, suffix="_chc", search_module="cfr_v2.chc", hit="article, section and URL"),
    _delete_command("chc", "CHC"),
)


CATALOGUE: tuple[Command, ...] = (
    # --- Intake ---------------------------------------------------------------------------------
    Command(
        id="intake.window",
        area="intake",
        title="A date window",
        effect="Queries BigQuery for the complaints raised in the window and admits them under the current "
        "release. Nothing calls a model until a worker runs them.",
        module="cfr_v2.intake",
        fields=(
            Field("start_date", "From", "date", required=True),
            Field("end_date", "To", "date", required=True, help="Inclusive."),
            ALLOW_INCOMPATIBLE,
        ),
        args=lambda v, folder: [
            "--start-date",
            v["start_date"].isoformat(),
            "--end-date",
            v["end_date"].isoformat(),
            *_flag(v["allow_incompatible"], "--allow-incompatible"),
        ],
        check=_window,
        job_title=lambda v: f"Intake · {v['start_date']:%-d %b} to {v['end_date']:%-d %b %Y}",
        summarize=_intake_counts,
        action="Admit the window",
        next=(Next("Start a worker", page=lambda job: "/system#system.worker"),),
        tags=("writes the database",),
    ),
    Command(
        id="intake.case_list",
        area="intake",
        title="A list of case numbers",
        effect="Admits the cases listed in a spreadsheet column, with the same BigQuery query as a date window. "
        "The case numbers it didn't return are written to missing.txt.",
        module="cfr_v2.intake",
        fields=(
            Field("cases", "Spreadsheet", "file", required=True, accept=".xlsx,.csv"),
            Field("column", "Column", required=True, default="case_no"),
            Field("sheet", "Worksheet", help="Otherwise the first."),
            ALLOW_INCOMPATIBLE,
        ),
        args=lambda v, folder: [
            "--case-nos-from",
            str(v["cases"]),
            "--column",
            v["column"],
            *_opt("--sheet", v["sheet"]),
            "--missing-out",
            _out(folder, "missing.txt"),
            *_flag(v["allow_incompatible"], "--allow-incompatible"),
        ],
        job_title=lambda v: f"Intake · cases in {Path(getattr(v['cases'], 'filename', '') or v['cases']).name}",
        summarize=_intake_counts,
        action="Admit the cases",
        next=(Next("Start a worker", page=lambda job: "/system#system.worker"),),
        tags=("writes the database",),
    ),
    Command(
        id="intake.synthetic",
        area="intake",
        title="Synthetic cases",
        effect="Admits synthetic cases (no customer data) under the current release. Nothing calls a model until "
        "a worker runs them. A seed used before gives only duplicates.",
        module="cfr_v2.intake",
        fields=(
            Field("count", "Cases", "int", required=True, default=3, minimum=1, maximum=500),
            Field(
                "seed",
                "Seed",
                "int",
                required=True,
                default=1,
                minimum=0,
                maximum=99,
                help="Case numbers come from the seed: SYN<seed><n>.",
            ),
        ),
        args=lambda v, folder: ["--synthetic", str(v["count"]), "--seed", str(v["seed"])],
        job_title=lambda v: f"Intake · {v['count']} synthetic cases, seed {v['seed']}",
        summarize=_intake_counts,
        action="Admit cases",
        next=(Next("Start a worker", page=lambda job: "/system#system.worker"),),
        tags=("writes the database",),
    ),
    Command(
        id="intake.sql",
        area="intake",
        title="Show the intake query",
        effect="Writes the BigQuery query intake would run, to read or check its cost. Runs nothing.",
        module="cfr_v2.intake",
        fields=(Field("by_case_no", "For a list of case numbers", "check", help="Otherwise, for a date window."),),
        args=lambda v, folder: ["--print-sql", *_flag(v["by_case_no"], "--case-nos-from", "cases.xlsx")],
        job_title=lambda v: "Intake query" + (" · by case number" if v["by_case_no"] else " · date window"),
        summarize=_copy_log_to("intake.sql"),
        action="Write the query",
        tags=("changes nothing",),
    ),
    # --- Routing --------------------------------------------------------------------------------
    Command(
        id="routing.publish",
        area="routing",
        title="Publish the verticals",
        effect="Stores the knowledge document as an INTERNAL artifact and prints its ref, for a release "
        "manifest's routing_verticals. Prints counts and the ref only.",
        module="cfr_v2.routing",
        fields=(Field("path", "Verticals document", "path", required=True, default=VERTICALS_DOCUMENT, must="file"),),
        args=lambda v, folder: ["publish-verticals", str(v["path"])],
        job_title=lambda v: "Publish the verticals",
        summarize=_printed(r"stored as (\S+)"),
        action="Publish",
        tags=("writes the database",),
    ),
    # --- Procedures -----------------------------------------------------------------------------
    Command(
        id="procedures.inspect",
        area="stores",
        group="procedures",
        title="Inspect PDFs",
        effect="Reports pages, text, tables and duplicates for a folder of procedure PDFs. Numbers and file names "
        "only, so the report can be shared. Stores nothing.",
        module="cfr_v2.procedures",
        fields=(Field("folder", "PDF folder", "path", required=True, must="dir"),),
        args=lambda v, folder: ["inspect", str(v["folder"]), "--out", _out(folder, "inspect.json")],
        job_title=lambda v: f"Inspect · {v['folder'].name}",
        summarize=_printed(r"^(\d+ of \d+ files read)"),
        action="Inspect",
        tags=("changes nothing",),
    ),
    Command(
        id="procedures.extract",
        area="stores",
        group="procedures",
        title="Extraction trial",
        effect="Extracts and redacts the PDFs' sections without storing anything, and writes the redacted text "
        f"to read. That text is procedure content. {KEEP_LOCAL}",
        module="cfr_v2.procedures",
        fields=(Field("folder", "PDF folder", "path", required=True, must="dir"),),
        args=lambda v, folder: ["extract", str(v["folder"]), "--out", _out(folder, "extract")],
        job_title=lambda v: f"Extraction trial · {v['folder'].name}",
        summarize=_wrote("extract", "file"),
        action="Extract",
        tags=("changes nothing", "keep output local"),
    ),
    Command(
        id="procedures.snapshot",
        area="stores",
        group="procedures",
        title="Snapshot",
        effect="Extracts, redacts and stores the PDFs and their sections as a new snapshot, and prints its ref. "
        "With a previous snapshot, unchanged PDFs aren't read again.",
        module="cfr_v2.procedures",
        fields=(
            Field("folder", "PDF folder", "path", required=True, must="dir"),
            Field(
                "previous",
                "Previous snapshot",
                "ref",
                choices=known_snapshots,
                help="Unchanged PDFs aren't read again.",
            ),
        ),
        args=lambda v, folder: ["snapshot", str(v["folder"]), *_opt("--previous", v["previous"])],
        job_title=lambda v: f"Snapshot · {v['folder'].name}",
        summarize=_printed(r"^snapshot: (\S+)"),
        action="Take the snapshot",
        next=(
            Next("Build its store", "stores.build", lambda job: {"snapshot": job.summary or ""}),
            Next(
                "Plan appending it to a store",
                "stores.append",
                lambda job: {"snapshot": job.summary or "", "plan": "on"},
            ),
        ),
        tags=("writes the database",),
    ),
    Command(
        id="procedures.add",
        area="stores",
        group="procedures",
        title="Add documents",
        effect="Makes a snapshot of the previous one's documents plus the PDFs chosen, and prints its ref. A PDF "
        "for a procedure already there becomes its new version when its dates are later. Only the chosen PDFs are "
        "read; they are stored, then deleted from this job's folder.",
        module="cfr_v2.procedures",
        fields=(
            Field("pdfs", "PDFs to add", "files", required=True, accept=".pdf"),
            Field(
                "previous",
                "Add to",
                "ref",
                required=True,
                default=_release_snapshot,
                choices=known_snapshots,
                help="The snapshot they join: its documents are kept, none read again.",
            ),
            Field(
                "leave_out",
                "Leave out",
                "lines",
                per_line=True,
                help="Earlier documents to drop, for a withdrawn procedure: a procedure key or file name per line.",
            ),
        ),
        args=lambda v, folder: [
            "snapshot",
            "--add-to",
            v["previous"],
            *[str(p) for p in v["pdfs"]],
            *[a for name in v["leave_out"] for a in ("--leave-out", name)],
            "--undated",
            "--delete-after",
        ],
        job_title=lambda v: f"Add documents · {len(v['pdfs'])} PDF{'' if len(v['pdfs']) == 1 else 's'}",
        summarize=_printed(r"^snapshot: (\S+)"),
        action="Add them",
        next=(
            Next(
                "Plan the append",
                "stores.append",
                lambda job: {
                    "snapshot": job.summary or "",
                    "from_ref": (job.form or {}).get("previous", ""),
                    "plan": "on",
                },
            ),
            Next("Build a new store instead", "stores.build", lambda job: {"snapshot": job.summary or ""}),
        ),
        tags=("writes the database",),
    ),
    *STORE_COMMANDS,
    # --- CHC articles (LDR-0050) ------------------------------------------------------------------
    Command(
        id="chc.inspect",
        area="stores",
        group="chc",
        title="Inspect articles",
        effect="Reports articles, sections, categories, and files that aren't articles or repeat another's URL, "
        "for a folder of help-center article JSON. Numbers and file names only, so the report can be shared. "
        "Stores nothing.",
        module="cfr_v2.chc",
        fields=(Field("folder", "Article folder", "path", required=True, must="dir"),),
        args=lambda v, folder: ["inspect", str(v["folder"]), "--out", _out(folder, "inspect.json")],
        job_title=lambda v: f"Inspect · {v['folder'].name}",
        summarize=_printed(r"^([\d,]+ articles; [\d,]+ sections)"),
        action="Inspect",
        tags=("changes nothing",),
    ),
    Command(
        id="chc.extract",
        area="stores",
        group="chc",
        title="Extraction trial",
        effect="Flattens and redacts every article without storing anything, and writes each one's text to read. "
        f"That text is article content. {KEEP_LOCAL}",
        module="cfr_v2.chc",
        fields=(Field("folder", "Article folder", "path", required=True, must="dir"),),
        args=lambda v, folder: ["extract", str(v["folder"]), "--out", _out(folder, "extract")],
        job_title=lambda v: f"Extraction trial · {v['folder'].name}",
        summarize=_printed(r"^([\d,]+ articles written)"),
        action="Extract",
        tags=("changes nothing", "keep output local"),
    ),
    Command(
        id="chc.snapshot",
        area="stores",
        group="chc",
        title="Snapshot",
        effect="Flattens, redacts and stores the folder's articles as a new CHC snapshot, and prints its ref. An "
        "article is known by its URL. With a previous snapshot, unchanged files aren't redacted again.",
        module="cfr_v2.chc",
        fields=(
            Field("folder", "Article folder", "path", required=True, must="dir"),
            Field(
                "previous",
                "Previous snapshot",
                "ref",
                choices=known_chc_snapshots,
                help="Unchanged files aren't redacted again.",
            ),
        ),
        args=lambda v, folder: ["snapshot", str(v["folder"]), *_opt("--previous", v["previous"])],
        job_title=lambda v: f"Snapshot · {v['folder'].name}",
        summarize=_printed(r"^snapshot: (\S+)"),
        action="Take the snapshot",
        next=(
            Next("Build its store", "stores.build_chc", lambda job: {"snapshot": job.summary or ""}),
            Next(
                "Plan appending it to a store",
                "stores.append_chc",
                lambda job: {"snapshot": job.summary or "", "plan": "on"},
            ),
        ),
        tags=("writes the database",),
    ),
    Command(
        id="chc.add",
        area="stores",
        group="chc",
        title="Add articles",
        effect="Makes a snapshot of the previous one's articles plus the files chosen, and prints its ref. A file "
        "with the URL of an article already there replaces it. Only the chosen files are read; they are stored, "
        "then deleted from this job's folder.",
        module="cfr_v2.chc",
        fields=(
            Field("files", "Article files", "files", required=True, accept=".json"),
            Field(
                "previous",
                "Add to",
                "ref",
                required=True,
                default=_released(CHC_SNAPSHOTS),
                choices=known_chc_snapshots,
                help="The snapshot they join: its articles are kept, none read again.",
            ),
            Field(
                "leave_out",
                "Leave out",
                "lines",
                per_line=True,
                help="Earlier articles to drop, for a withdrawn one: a URL or path per line.",
            ),
        ),
        args=lambda v, folder: [
            "add",
            v["previous"],
            *[str(p) for p in v["files"]],
            *[a for name in v["leave_out"] for a in ("--leave-out", name)],
            "--delete-after",
        ],
        job_title=lambda v: f"Add articles · {len(v['files'])} file{'' if len(v['files']) == 1 else 's'}",
        summarize=_printed(r"^snapshot: (\S+)"),
        action="Add them",
        next=(
            Next(
                "Plan the append",
                "stores.append_chc",
                lambda job: {
                    "snapshot": job.summary or "",
                    "from_ref": (job.form or {}).get("previous", ""),
                    "plan": "on",
                },
            ),
            Next("Build a new store instead", "stores.build_chc", lambda job: {"snapshot": job.summary or ""}),
        ),
        tags=("writes the database",),
    ),
    *CHC_STORE_COMMANDS,
    Command(
        id="procedures.sources_export",
        area="releases",
        title="Export evidence sources",
        effect="Writes an evidence-source version, with its proposals and change log, to a workbook to edit.",
        module="cfr_v2.registry.evidence_sources",
        fields=(Field("version", "Version", "choice", required=True, choices=_registry("evidence_sources")),),
        args=lambda v, folder: ["export", v["version"], _out(folder, f"{v['version']}.xlsx")],
        job_title=lambda v: f"Export · {v['version']}",
        summarize=lambda folder, code: "workbook" if code == 0 else None,
        action="Export",
        tags=("changes nothing",),
    ),
    Command(
        id="procedures.sources_import",
        area="releases",
        title="Import evidence sources",
        effect="Adds an edited workbook's proposals and change log to its version's in registry/. "
        "That changes files in the repository: review them with git diff, then commit.",
        module="cfr_v2.registry.evidence_sources",
        fields=(Field("workbook", "Workbook", "file", required=True, accept=".xlsx"),),
        args=lambda v, folder: ["import", str(v["workbook"])],
        job_title=lambda v: f"Import · {Path(getattr(v['workbook'], 'filename', '') or v['workbook']).name}",
        action="Import",
        tags=("changes repository files",),
    ),
    Command(
        id="procedures.sources_check",
        area="releases",
        title="Check evidence sources",
        effect="Validates and lints every evidence-source version in registry/. Changes nothing.",
        module="cfr_v2.registry.evidence_sources",
        args=lambda v, folder: ["check"],
        job_title=lambda v: "Check evidence sources",
        action="Check",
        tags=("changes nothing",),
    ),
    # --- Evaluation: per stage, export for review, then score the review (LDR-0042) -------------
    *(command for stage in REVIEWED for command in _review_commands(*stage)),
    # --- Cases: act on selected runs (LDR-0045) ----------------------------------------------------
    Command(
        id="cases.rerun",
        area="cases",
        title="Re-run from a stage",
        effect="Each selected run gets a new run under the current release: the stages before the one chosen "
        "are reused, that stage and every one after it run again. The runs it starts from stay as they are. "
        "Preview first: it counts what would be re-run, and why the rest wouldn't.",
        module="cfr_v2.runtime.rerun",
        fields=(
            Field("stage", "Re-run from", "mode", required=True, default="c04.routing", choices=tuple(RERUN_STAGES)),
            Field(
                "include_failed",
                "Include failed runs",
                "check",
                help="When the stages before the one chosen succeeded. Otherwise only Plan-ready runs.",
            ),
            Field("count_only", "Preview only", "check", default=True, help="Counts; queues nothing."),
        ),
        args=lambda v, folder: [
            "--stage",
            v["stage"],
            "--runs-file",
            str(folder / "inputs" / RUNS_FILE),
            *_flag(v["include_failed"], "--include-failed"),
            *_flag(v["count_only"], "--count-only"),
            "--out",
            _out(folder, "rerun.jsonl"),
        ],
        job_title=lambda v: (
            f"Re-run from {dict(RERUN_STAGES)[v['stage']]} · {v.get('runs', 0):,} runs"
            + (" · preview" if v["count_only"] else "")
        ),
        summarize=_printed(r"^(?:preview: )?([\d,]+ runs (?:to re-run|queued to re-run) from .+)$"),
        action="Start",
        next=(
            Next(
                "Re-run them",
                "cases.rerun",
                lambda job: {"count_only": ""},
                when=lambda job: job.status.value == "done" and "--count-only" in job.argv,
            ),
            Next(
                "Start a worker",
                page=lambda job: "/system#system.worker",
                when=lambda job: job.status.value == "done" and "--count-only" not in job.argv,
            ),
        ),
        tags=("writes the database",),
        posts_to="/cases/rerun",
    ),
    Command(
        id="cases.retire",
        area="cases",
        title="Retire",
        effect="Hides the selected runs from this list (unless Retired runs asks for them), the evaluation "
        "exports, the pipeline counts and re-runs. Nothing is deleted: Restore brings them back. Runs queued or "
        "running are skipped: cancel them first.",
        module="cfr_v2.runtime.retire",
        fields=(
            Field(
                "reason",
                "Reason",
                help="A few words for the record, such as “phase-d runs”. At most 200 characters; never case details.",
            ),
        ),
        args=lambda v, folder: [
            "retire",
            "--runs-file",
            str(folder / "inputs" / RUNS_FILE),
            *_opt("--reason", v["reason"]),
        ],
        job_title=lambda v: f"Retire · {v.get('runs', 0):,} runs",
        summarize=_printed(r"^([\d,]+ runs retired)$"),
        action="Retire",
        tags=("writes the database",),
        posts_to="/cases/retire",
    ),
    Command(
        id="cases.restore",
        area="cases",
        title="Restore",
        effect="Brings the selected retired runs back into the list, the exports, the counts and re-runs. "
        "Runs that aren't retired are skipped.",
        module="cfr_v2.runtime.retire",
        args=lambda v, folder: ["restore", "--runs-file", str(folder / "inputs" / RUNS_FILE)],
        job_title=lambda v: f"Restore · {v.get('runs', 0):,} runs",
        summarize=_printed(r"^([\d,]+ runs restored)$"),
        action="Restore",
        tags=("writes the database",),
        posts_to="/cases/restore",
    ),
    Command(
        id="cases.purge",
        area="cases",
        title="Purge",
        effect="Deletes the selected retired runs and every row of theirs: results, history, the job, the "
        "admission. A log keeps what was purged and when. Stored artifacts stay. Runs not retired, and runs "
        "whose re-runs aren't selected too, are skipped. Once a case's admitted run is purged, intake can admit "
        "it again.",
        module="cfr_v2.runtime.retire",
        fields=(
            Field("confirm", "Type the number of runs selected", required=True, help="As the bar above shows it."),
            Field("reason", "Reason", help="A few words for the log. At most 200 characters; never case details."),
        ),
        args=lambda v, folder: [
            "purge",
            "--runs-file",
            str(folder / "inputs" / RUNS_FILE),
            "--confirm",
            str(v["runs"]),
            *_opt("--reason", v["reason"]),
        ],
        job_title=lambda v: f"Purge · {v.get('runs', 0):,} runs",
        summarize=_printed(r"^([\d,]+ runs purged)$"),
        action="Purge for good",
        tags=("deletes data",),
        warning=(
            "critical",
            "Purging can't be undone.",
            (
                "The runs and their results are deleted from the state database. Only the purge log says they "
                "existed. Retiring hides runs and can be undone: purge only runs you're sure of."
            ),
        ),
        posts_to="/cases/purge",
    ),
    # --- System ---------------------------------------------------------------------------------
    Command(
        id="system.worker",
        area="system",
        title="Worker",
        effect="Runs queued case runs through the stages, up to the limits below, then stops; every run calls the "
        "models. At a limit it finishes the cases it holds, and the rest stay queued. It refuses to start when "
        "more runs are queued than the cap, or when a queued release doesn't match this code.",
        module="cfr_v2.runtime",
        fields=(
            Field(
                "max_cases",
                "Run at most this many cases",
                "int",
                required=True,
                default=10,
                minimum=1,
                help="Then it stops.",
            ),
            Field(
                "max_calls",
                "Take no new case after this many model calls",
                "int",
                minimum=1,
                help="A case makes about 6, plus 3 per claim. Running cases finish, so it can go over.",
            ),
            Field(
                "max_queued",
                "Don't start if more than this are queued",
                "int",
                required=True,
                default=10,
                minimum=0,
                help="Check the queue above first.",
            ),
            Field(
                "lanes",
                "Lanes",
                "choice",
                required=True,
                default="batch,realtime",
                choices=(("batch,realtime", "Batch and realtime"), ("batch", "Batch"), ("realtime", "Realtime")),
            ),
            Field("drain_timeout", "Seconds to finish on stop", "float", required=True, default=30, minimum=0),
            ALLOW_INCOMPATIBLE,
        ),
        args=lambda v, folder: [
            "--lanes",
            v["lanes"],
            "--max-cases",
            str(v["max_cases"]),
            *_opt("--max-calls", v["max_calls"]),
            "--max-queued",
            str(v["max_queued"]),
            "--drain-timeout",
            f"{v['drain_timeout']:g}",
            *_flag(v["allow_incompatible"], "--allow-incompatible"),
        ],
        job_title=lambda v: f"Worker · at most {v['max_cases']} cases",
        long_running=True,
        action="Start the worker",
        tags=("calls gpt-5", "writes the database", "long-running"),
    ),
    Command(
        id="system.cancel",
        area="system",
        title="Cancel queued runs",
        effect="Takes a release's queued case runs off the queue, so no worker runs them: test intakes, or "
        "runs under a release that no longer matches the code, which stop a worker from starting. Each "
        "run records Cancelled; nothing is deleted, and running ones are left alone. To process a case "
        "after all, admit it again.",
        module="cfr_v2.runtime.cancel",
        fields=(
            Field("release", "Release", "choice", required=True, choices=_releases),
            Field("dry_run", "Only count them", "check", help="Changes nothing: says how many are queued."),
        ),
        args=lambda v, folder: ["--release", v["release"], *_flag(v["dry_run"], "--dry-run")],
        job_title=lambda v: f"Cancel queued runs · {v['release']}" + (" · count only" if v["dry_run"] else ""),
        summarize=_printed(r"^([\d,]+ queued runs under [^\s;]+(?: cancelled|; nothing changed \(dry run\)))$"),
        action="Cancel them",
        tags=("writes the database",),
    ),
    Command(
        id="system.smoke",
        area="system",
        title="Gateway checks",
        effect="Checks the model gateway with a few small calls: plain text, JSON output and trace headers, or "
        "the embedding model.",
        module="cfr_v2.llm.smoke",
        fields=(
            Field(
                "check",
                "Check",
                "choice",
                required=True,
                default="models",
                choices=(
                    ("models", "Chat models"),
                    ("embeddings", "Embedding model"),
                    ("embeddings-load", "Embedding model under a build's load"),
                ),
            ),
        ),
        args=lambda v, folder: {"models": [], "embeddings": ["--embeddings"]}.get(v["check"], ["--embeddings-load"]),
        job_title=lambda v: "Gateway check" + ("" if v["check"] == "models" else f" · {v['check']}"),
        summarize=_printed(r"^smoke: (\w+)"),
        action="Check",
        tags=("calls gpt-5",),
    ),
    Command(
        id="system.migrate",
        area="system",
        title="Database migrations",
        effect="Applies pending migrations to the state database. Intake and workers refuse to start until it "
        "is current.",
        module="cfr_v2.state.migrate",
        args=lambda v, folder: [],
        job_title=lambda v: "Migrations",
        summarize=_printed(r"^applied: (.*)"),
        action="Migrate",
        tags=("writes the database",),
    ),
    Command(
        id="system.tests",
        area="system",
        title="Tests",
        effect="Runs the test suite. Database tests use the local Postgres and RustFS, and skip when they're down.",
        module="pytest",
        fields=(
            Field(
                "suite",
                "Suite",
                "choice",
                required=True,
                default="offline",
                choices=(
                    ("offline", "Offline: unit and telemetry"),
                    ("db", "Database, without the slow ones"),
                    ("all", "Everything"),
                ),
            ),
        ),
        args=lambda v, folder: [
            "-q",
            *{"offline": ["tests/unit", "tests/telemetry"], "db": ["tests/db", "-m", "not slow"]}.get(v["suite"], []),
        ],
        job_title=lambda v: f"Tests · {v['suite']}",
        summarize=_printed(r"^=*\s*(\d+ (?:passed|failed|errors?)\b.*?)\s*=*$"),
        action="Run the tests",
    ),
    # --- Optimize (LDR-0027) --------------------------------------------------------------------
    Command(
        id="optimize.template",
        area="optimize",
        title="Gold template",
        effect="Pass 1 only: writes its gold workbook for the cases listed, every item to label. The other prompts "
        "are labelled by their stage's review: export it on the Evaluation page. Reads the state database and the "
        f"artifact store. The workbook holds case text. {KEEP_LOCAL}",
        module="cfr_v2.optimize",
        fields=(
            Field("prompt", "Prompt", "choice", required=True, default="c02.pass1", choices=_gold_prompts),
            Field("case_nos", "Case numbers", "lines", help="One per line.", either=True),
            Field("cases_file", "Or a text file of them", "file", accept=".txt,.csv", either=True),
        ),
        args=lambda v, folder: [
            "template",
            v["prompt"],
            *[a for c in v["case_nos"] for a in ("--case-no", c)],
            *_opt("--cases-file", v["cases_file"]),
            "--out",
            _out(folder, f"gold_{v['prompt']}.xlsx"),
        ],
        check=_one_of("case_nos", "cases_file", message="Cases: type case numbers or choose a file, not both."),
        job_title=lambda v: (
            f"Gold template · {_prompt_title(v['prompt'])}"
            + (f" · {len(v['case_nos'])} cases" if v["case_nos"] else "")
        ),
        summarize=_printed(r"^(wrote .*)$"),
        action="Write the workbook",
        next=(
            Next(
                "Check the filled workbooks",
                "optimize.check",
                lambda job: {"prompt": (job.form or {}).get("prompt", "")},
            ),
        ),
        tags=("changes nothing", "keep output local"),
    ),
    Command(
        id="optimize.check",
        area="optimize",
        title="Check the gold set",
        effect="Reads reviewed workbooks (the stage's review, exported on the Evaluation page) or Pass 1's filled gold "
        "workbooks back into examples, lists what to fix (by case and row) and shows the train, validation and test "
        "split. Rows nobody answered are left out. Fewer than 20 examples is refused. Keeps the workbooks for the runs.",
        module="cfr_v2.optimize",
        fields=(
            Field("prompt", "Prompt", "choice", required=True, default="c02.pass1", choices=_prompts),
            Field("gold", "Reviewed or filled workbooks", "files", required=True, accept=".xlsx"),
            Field("seed", "Split seed", "int", required=True, default=1, minimum=0),
        ),
        args=lambda v, folder: ["check", v["prompt"], *map(str, v["gold"]), "--seed", str(v["seed"])],
        job_title=lambda v: (
            f"Gold set · {_prompt_title(v['prompt'])} · {len(v['gold'])} workbook"
            + ("" if len(v["gold"]) == 1 else "s")
        ),
        summarize=_check_summary,
        action="Check",
        next=(
            Next(
                "Optimize", "optimize.run", lambda job: {"prompt": (job.form or {}).get("prompt", ""), "gold": job.id}
            ),
            Next(
                "Score the baseline",
                "optimize.baseline",
                lambda job: {"prompt": (job.form or {}).get("prompt", ""), "gold": job.id},
            ),
        ),
        tags=("changes nothing", "keep output local"),
    ),
    Command(
        id="optimize.baseline",
        area="optimize",
        title="Baseline",
        effect="Scores the prompt as it is on the gold set's validation and test splits: one model call per "
        "example. Changes nothing.",
        module="cfr_v2.optimize",
        fields=(
            Field("prompt", "Prompt", "choice", required=True, default="c02.pass1", choices=_prompts),
            Field(
                "gold",
                "Gold set",
                "job",
                required=True,
                source="optimize.check",
                help="A gold set this prompt's workbooks were checked into.",
            ),
            Field(
                "cap",
                "At most this many model calls",
                "int",
                required=True,
                default=500,
                minimum=10,
                maximum=20000,
                help="The run stops here, whatever the method's budget.",
            ),
        ),
        args=lambda v, folder: ["baseline", *_gold_args(v), "--cap", str(v["cap"])],
        check=_same_prompt,
        job_title=lambda v: f"Baseline · {_prompt_title(v['prompt'])}",
        summarize=_printed(r"^baseline: (test .*?) \("),
        action="Score",
        tags=("calls gpt-5",),
        estimate=lambda ctx: Estimate("At most {calls} model calls: it stops at the cap.", 500, 1, field="cap"),
    ),
    Command(
        id="optimize.run",
        area="optimize",
        title="Optimize",
        effect="Rewrites the prompt's instructions on the gold set's train and validation splits, then scores the "
        "prompt as it is and the candidate on the held-out test split. Instructions only: no examples go into the "
        "prompt. When the candidate is better on test, it writes a patch to review and commit.",
        module="cfr_v2.optimize",
        fields=(
            Field("prompt", "Prompt", "choice", required=True, default="c02.pass1", choices=_prompts),
            Field(
                "gold",
                "Gold set",
                "job",
                required=True,
                source="optimize.check",
                help="A gold set this prompt's workbooks were checked into.",
            ),
            Field("method", "Method", "choice", required=True, default="gepa", choices=METHODS),
            Field(
                "budget",
                "Budget",
                "choice",
                required=True,
                default="light",
                choices=BUDGETS,
                help="How hard the method searches; the cap below is the limit either way.",
            ),
            Field(
                "cap",
                "At most this many model calls",
                "int",
                required=True,
                default=500,
                minimum=10,
                maximum=20000,
                help="The run stops here, whatever the method's budget.",
            ),
            Field(
                "seed",
                "Seed",
                "int",
                required=True,
                default=1,
                minimum=0,
                help="The split's seed: keep the gold set's to compare runs.",
            ),
        ),
        args=lambda v, folder: [
            "run",
            *_gold_args(v),
            "--method",
            v["method"],
            "--budget",
            v["budget"],
            "--cap",
            str(v["cap"]),
            "--seed",
            str(v["seed"]),
            "--out",
            _out(folder, "run"),
        ],
        check=_same_prompt,
        job_title=lambda v: f"Optimize · {_prompt_title(v['prompt'])} · {v['method']}, {v['budget']}",
        summarize=_run_summary,
        action="Optimize",
        next=(
            Next(
                "See the results",
                page=lambda job: (
                    f"/optimize?{urlencode({'prompt': (job.form or {}).get('prompt', ''), 'run': job.id})}#results"
                ),
                when=lambda job: job.finished,
            ),
        ),
        tags=("calls gpt-5", "long-running", "keep output local"),
        estimate=lambda ctx: Estimate("At most {calls} model calls: the run stops at the cap.", 500, 1, field="cap"),
    ),
)

BY_ID: dict[str, Command] = {c.id: c for c in CATALOGUE}


def _current_pin(key: str) -> Callable[[Context], str | None]:
    def pin(ctx: Context) -> str | None:
        try:
            return getattr(ReleaseRegistry(ctx.root / "registry").load(ctx.env.get("CFR_RELEASE_ID", "")), key)
        except (OSError, ValueError, yaml.YAMLError):
            return None

    return pin


# The release form on the Releases page (release_files.write_release).
NEW_RELEASE: tuple[Field, ...] = (
    Field(
        "base",
        "Based on",
        "choice",
        required=True,
        default=lambda ctx: ctx.env.get("CFR_RELEASE_ID"),
        choices=_registry("releases"),
        help="Its file is copied: stage versions and everything else stay as they are.",
    ),
    Field("release_id", "New release id", required=True, help="Lower-case letters, digits, dots and hyphens."),
    Field(
        "procedure_snapshot",
        "Procedure snapshot",
        "ref",
        required=True,
        default=_current_pin("procedure_snapshot"),
        choices=known_snapshots,
        help="The worker searches its LightRAG store, so build that first.",
    ),
    Field(
        "chc_snapshot",
        "CHC snapshot",
        "ref",
        default=_current_pin("chc_snapshot"),
        clearable=True,
        choices=known_chc_snapshots,
        help="What C07 searches for servicing guidance. Build its store first. Needed by a release that runs C07.",
    ),
    Field(
        "routing_verticals",
        "Knowledge document",
        "ref",
        required=True,
        default=_current_pin("routing_verticals"),
        choices=known_verticals,
        help="Publish a new one under Routing → Publish the verticals.",
    ),
)


def for_area(area: str) -> list[Command]:
    return [c for c in CATALOGUE if c.area == area]


__all__ = ["BY_ID", "CATALOGUE", "Command", "Context", "Field", "FormError", "for_area", "save_upload"]
