"""System names in documents, found by the words around them (LDR-0061 §4). No model: every name is in
the text it is listed with, and a person decides whether it is a system.

A name is **clear** when the text treats it as one ("log in to X", "the X system"), or sends the reader to it
("look up the hold in X") in two documents or more. Otherwise it is **possible**.

Ordinary words are capitalised too, at the start of a sentence or in a heading. The documents themselves
tell them apart: a word they also write in lower case isn't a name. A phrase of such words ("Letter Vault")
may still be one, if the phrase itself is never in lower case: it is listed as possible, however often it is
seen, until the text calls it a system.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from importlib import resources
from itertools import pairwise

from cfr_v2.redaction import PII_TOKEN

NAME_WORDS = 8  # a longer run of capitalised words is a heading
EXAMPLES = 3
SNIPPET = 220
REACH = 120  # characters after "search for…" that its "in X" may come within

WRAP = "\u2028"  # where a line of the page ended inside a sentence
_GAP = f"[ {WRAP}]"
_UP, _LOW = "A-ZÀ-ÖØ-Þ", "a-zß-öø-ÿ"
_ANY = f"{_UP}{_LOW}0-9"
_WORD = rf"(?:[{_LOW}]{{1,2}}[{_UP}][{_ANY}]*|[{_UP}][{_ANY}]*|[0-9]{{1,2}}[{_UP}][{_ANY}]+)(?:[&/_\-][{_ANY}]+)*"
# "Orbit 360" too. It reads past NAME_WORDS, so that a long run is seen to be one and never cut into a name
_NUMBER = rf"[0-9]{{1,4}}\b(?!{_GAP}(?:times|minutes|hours|(?:business )?days|weeks|months|years)\b)"
_ITEM = rf"{_WORD}(?:{_GAP}(?:{_WORD}|{_NUMBER})){{0,{NAME_WORDS + 4}}}"
_NAME = rf"(?P<name>{_ITEM})"


def _cue(words: str) -> str:
    """Words to look for, in any case; those of several may be on two lines of the page."""
    return rf"(?i:{words.replace(' ', _GAP)})"


_THE = rf"(?:{_cue('the|your|our|an?')}{_GAP})?"
_KIND = _cue(
    "systems?|tools?|platforms?|databases?|portals?|screens?|software|dashboards?|repository|workstation|apps?"
)
_INTO = "in to|into|on to|onto"
# "Login Screen" isn't "log in to Screen": without a "to" there has to be an article
_SIGN_IN = (
    rf"\b{_cue('log|logs|logged|logging|sign|signs|signed|signing')}(?:{_GAP}|-)?"
    rf"(?:{_cue(_INTO)}|{_cue('in|on')}(?={_GAP}{_cue('the|your|our|an?')}{_GAP}))"
)
_AND = rf"(?:,{_GAP}(?:{_cue('and|or')}{_GAP})?|{_GAP}{_cue('and|or')}{_GAP})(?:{_cue('the')}{_GAP})?"
_MORE = re.compile(rf"{_AND}{_NAME}")  # "log in to X and Y"

STRONG, WEAK = "strong", "weak"
LISTED, AN_APPLICATION = "listed as a system", "called an application"
# The name is right beside these words.
BESIDE: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("signed in to", STRONG, re.compile(rf"{_SIGN_IN}{_GAP}{_THE}{_NAME}")),
    ("called a system", STRONG, re.compile(rf"\b{_NAME}{_GAP}{_KIND}\b")),
    # Weak: most applications in our procedures are for a card
    (AN_APPLICATION, WEAK, re.compile(rf"\b{_NAME}{_GAP}{_cue('applications?')}\b")),
    ("opened", WEAK, re.compile(rf"\b{_cue('open|access|launch|navigate to|go to|refer to')}{_GAP}{_THE}{_NAME}")),
    ("looked in", WEAK, re.compile(rf"\b{_cue('search|check')}{_GAP}{_THE}{_NAME}")),
    ("reached through", WEAK, re.compile(rf"\b{_cue('via|using|through|within')}{_GAP}{_THE}{_NAME}")),
)
STRONG_USES = {use for use, strength, _ in BESIDE if strength == STRONG} | {LISTED}
# The name comes later in the sentence: "look up the hold in Step 2 in X" has two places to try.
LATER: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "looked in",
        re.compile(
            rf"\b{_cue('search|look up|look|check|review|view|find|found|locate|located|available|verify|confirm')}\b"
            rf"|\b{_cue('displayed|shown|stored|housed')}\b"
        ),
        re.compile(rf"\b{_cue('in|on')}{_GAP}{_THE}{_NAME}"),
    ),
    (
        "written to",
        re.compile(
            rf"\b{_cue('record|recorded|document|documented|note|noted|enter|entered|update|updated|save|saved')}\b"
            rf"|\b{_cue('upload|uploaded|submit|submitted')}\b|\b{_cue('log|logged')}(?!{_GAP}{_cue(_INTO)}\b)\b"
        ),
        re.compile(rf"\b{_cue('in|into|on|to')}{_GAP}{_THE}{_NAME}"),
    ),
)
_NAMES = rf"(?P<names>{_ITEM}(?:{_AND}{_ITEM})*)"


def _lists(kinds: str) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """ "Systems such as X and Y", and "the X and Y systems"."""
    such_as = rf"(?:{_cue('such as|like|including')}|\(e\.g\.,?)"
    return (
        re.compile(rf"\b{_cue(kinds)}{_GAP}{such_as}{_GAP}(?:{_cue('the')}{_GAP})?{_NAMES}"),
        re.compile(rf"\b{_NAMES}{_GAP}{_cue(kinds)}\b"),
    )


LISTS = (
    (STRONG, *_lists("systems|tools|platforms|databases|portals|screens")),
    (WEAK, *_lists("applications|apps")),  # "Platinum and Gold applications" are for cards
)
_MASKED = re.compile(rf"{_SIGN_IN}{_GAP}{_THE}{re.escape(PII_TOKEN)}|{re.escape(PII_TOKEN)}{_GAP}{_KIND}\b")
_DEFINED = re.compile(
    rf"\b((?:{_WORD}|of|and|for|the)(?:{_GAP}(?:{_WORD}|of|and|for|the)){{1,7}}){_GAP}\(([A-Z][A-Za-z0-9]{{1,9}})\)"
)
# The end of what a verb reaches: not the full stop of "$1.50", "p. 3", "No. 4" or "e.g."
_STOP = re.compile(
    r"[;:?!](?=\s|$)|[\n|]|(?<!\be\.g)(?<!\bi\.e)\.(?=\s|$)"
    r"(?!(?<=\bp\.)\s[0-9])(?!(?<=\bpp\.)\s[0-9])(?!(?<=\b[Nn]o\.)\s[0-9])"
)
_TOKEN = re.compile(rf"[{_ANY}]+(?:[&\-][{_ANY}]+)*")
_BREAK = re.compile(r"[.;:!?,](?=\s|$)|[\n|]")  # no name runs over one


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


def _listed(name: str) -> frozenset[str]:
    """A word list in ``words/``, in Snowball's format: one word a line, and "|" starts a comment."""
    lines = resources.files(__package__).joinpath("words", name).read_text(encoding="utf-8").splitlines()
    return frozenset(word for line in lines if (word := line.partition("|")[0].strip()))


# The words of a sentence, to see where a name starts and ends. Ordinary English only: what our documents call people,
# products and papers is pruned afterwards, from a file (``prune``). Snowball's list and Microsoft's table are used
# whole, and the verbs of its A-Z; what we add to them is here.
_GRAMMAR = _listed("snowball-english.txt")
_VERBS = _listed("microsoft-ui-verbs.txt") | _words(
    """
    press type tap launch navigate review check view confirm verify update submit find locate look sign refer contact
    advise ask use uses using via within yes
    """
)
_PARTS = _words("step steps section table appendix figure page notes")  # how a document refers to itself
_AROUND = _GRAMMAR | _VERBS | _PARTS
# These are words of names too ("Document Vault", "Message Hub"), so they go only when what follows is a name by itself
# ("Document Finch", "Download Orbit").
_MAYBE = (_listed("microsoft-a-z-verbs.txt") | _words("document note record")) - _AROUND
# A heading going on after the name: "Log In To Orbit Select The Account".
_ONWARD = _words("the a an to then when if or select click enter")
# What a longer name may add to a system's: "X Home Page" is a page of X, "X Console" may be another system.
_PAGES = _words("home page pages screen screens tab menu login logon search results website api app inbox")
_LOWER = re.compile(rf"\b[{_LOW}]{{2,}}\b")
_LOWER_PAIR = re.compile(rf"\b(?=([{_LOW}]{{2,}}{_GAP}[{_LOW}]{{2,}})\b)")
_CAPITALISED = re.compile(rf"\b[{_UP}][{_LOW}]+\b")
_CAPITAL_PAIR = re.compile(rf"\b(?=({_WORD} {_WORD})\b)")  # on one line
ORDINARY_WORD = "our documents also use it as an ordinary word"
ORDINARY = 0.1  # a word written in lower case this often, against capitalised, is an ordinary one
_A_SYSTEM = re.compile(rf" {_cue('systems?|tools?|platforms?|software')}$")  # what a full name ends in
_TRAILING = re.compile(rf"(?: (?:{_KIND}|{_cue('applications?')}))+$")
_END = r"[^\s|]*[^\s|.,;:)\]]"  # a link ends before the sentence's own punctuation
_LINK = re.compile(
    rf"(?:https?://|www\.){_END}|[^\s|]+@{_END}|\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|org)\b(?:{_END})?", re.IGNORECASE
)


@dataclass(frozen=True)
class Source:
    """One section of a stored document."""

    kind: str  # procedures, chc
    document_id: str  # two articles can share a title
    document: str
    section: str
    where: str  # pages, or a link
    text: str

    @property
    def id(self) -> tuple[str, str]:
        return self.kind, self.document_id


@dataclass(frozen=True)
class Example:
    use: str
    strength: str
    source: Source
    snippet: str


@dataclass(frozen=True)
class Known:
    """A system we already know of, from a file kept outside the repository."""

    name: str
    status: str = ""
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Candidate:
    name: str
    also: tuple[str, ...]
    stands_for: tuple[str, ...]  # a short name the documents give more than one full name: perhaps several systems
    clear: bool
    known: str | None  # its status in the known list; None when it isn't there
    mentions: int
    documents: Mapping[str, int]  # by kind of document
    uses: Mapping[str, int]
    examples: tuple[Example, ...]
    proper: tuple[str, ...] = ()  # the words of it that are names by themselves

    @property
    def called(self) -> bool:
        """The text itself treats it as a system."""
        return any(use in STRONG_USES for use in self.uses)

    @property
    def document_count(self) -> int:
        return sum(self.documents.values())


@dataclass(frozen=True)
class NotSystem:
    """A term that is no system, from a file kept outside the repository."""

    term: str
    whole: bool  # the whole name; otherwise one word, and a name goes when all its words are listed
    why: str = ""


@dataclass(frozen=True)
class LeftOut:
    candidate: Candidate
    why: str

    @property
    def check(self) -> bool:
        """People are told to sign in to it, so it may be a system after all."""
        return "signed in to" in self.candidate.uses


@dataclass(frozen=True)
class Found:
    candidates: tuple[Candidate, ...]
    left_out: tuple[LeftOut, ...]
    sources: int
    documents: Mapping[str, int]
    masked: int  # places a system's name may have been masked as a person's
    unseen: tuple[str, ...]  # known systems no document names


@dataclass
class _Seen:
    uses: Counter[str] = field(default_factory=Counter)
    strong: set[tuple[str, str]] = field(default_factory=set)  # documents
    weak: set[tuple[str, str]] = field(default_factory=set)
    examples: list[Example] = field(default_factory=list)

    def merge(self, other: _Seen) -> None:
        self.uses += other.uses
        self.strong |= other.strong
        self.weak |= other.weak
        self.examples += other.examples

    @property
    def clear(self) -> bool:
        return bool(self.strong) or len(self.weak) >= 2


def name_key(name: str) -> str:
    """The same name however it is punctuated: Pay-Lens, PayLens, Pay_Lens."""
    if not name.isascii():
        name = "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.combining(c))
    return re.sub(r"[\W_]", "", name).casefold()


def _spaced(text: str) -> str:
    return text.replace(WRAP, " ")


def clean(text: str) -> str:
    """The text with nothing between a name and the words around it: no links, quote or emphasis marks, plain spaces,
    and a line that only ended because the page did marked as such. Table rows, lists and paragraphs stay apart."""
    text = _LINK.sub(" (link) ", unicodedata.normalize("NFC", text))  # in its place, so nothing joins up over it
    text = re.sub(r"\u00ad\n?|[\u200b-\u200d\u2060\ufeff]", "", text)  # nobody sees these
    text = re.sub(r"[^\S\r\n]", " ", text.replace("\u2019", "'"))
    text = re.sub(r"[\u2010\u2011]|(?<=\w)\u2013(?=\w)", "-", text)
    text = re.sub(r"[\u201c\u201d\u2018\"`\[\]]|\*\*|__|(?<!\w)[*_](?=\w)|(?<=\w)[*_](?!\w)|(?<!\w)'|'(?!\w)", "", text)
    text = re.sub(r" *\r?\n *", "\n", re.sub(r" {2,}", " ", text))
    return re.sub(r"(?<=[^\n.;:!?|])\n(?=[^\n|\-*\u2022\u25cf])(?![0-9]+[.)] )", WRAP, text)


def _sections(sources: Iterable[Source]) -> Iterable[tuple[Source, str]]:
    """Every text to read, once: a document's title, each section's, and what the section says."""
    read: set[tuple[tuple[str, str], str]] = set()
    for source in sources:
        for heading in (source.document, source.section):
            if heading and (source.id, heading) not in read:
                read.add((source.id, heading))
                yield source, clean(heading)
        yield source, clean(source.text)


class Words:
    """Which capitalised words are names, by how the documents write them elsewhere."""

    def __init__(self, texts: Iterable[str]) -> None:
        self._lower: Counter[str] = Counter()
        self._capitalised: Counter[str] = Counter()
        self._lower_pairs: set[str] = set()
        self._pairs: set[str] = set()
        for text in texts:
            self._lower.update(_LOWER.findall(text))
            self._capitalised.update(w.lower() for w in _CAPITALISED.findall(text))
            self._lower_pairs.update(_spaced(m[1]) for m in _LOWER_PAIR.finditer(text))
            self._pairs.update(m[1] for m in _CAPITAL_PAIR.finditer(text))

    def proper(self, name: str) -> tuple[str, ...]:
        """The words of it that are names by themselves."""
        return tuple(w for w in re.split(r"[ \-/]", name) if w and self._proper(w, False))

    def a_name(self, name: str, *, shouted: bool = False) -> bool:
        """At least one of its words is: "Case Entry Tool" may be ordinary words, "Zephyr Console" isn't. ``shouted``:
        it stands in a line all in capitals, so its own capitals say nothing."""
        return any(self._proper(w, shouted) for w in re.split(r"[ \-/]", name) if w)

    def a_phrase(self, name: str) -> bool:
        """Ordinary words, but never put together in lower case."""
        words = name.lower().split(" ")
        return len(words) > 1 and not any(" ".join(p) in self._lower_pairs for p in pairwise(words))

    def unwrapped(self, name: str, before: bool) -> str:
        """A name that runs over the end of a line, as far as other lines write it together. ``before``: the words
        that make it a name come after it, so its last line is the sure one."""
        kept, *rest = name.split(WRAP)[:: -1 if before else 1]
        for part in rest:
            first, second = (part, kept) if before else (kept, part)
            if f"{first.split(' ')[-1]} {second.split(' ')[0]}" not in self._pairs:
                break
            kept = f"{first} {second}"
        return kept

    def _proper(self, word: str, shouted: bool) -> bool:
        if word.isdigit():
            return False
        if sum(c.isupper() for c in word) >= 2 and not shouted:
            return word == "IT" or word.casefold() not in _GRAMMAR
        if word.casefold() in _AROUND | _MAYBE:
            return False
        return self._lower[word.lower()] <= ORDINARY * max(self._capitalised[word.lower()], shouted)


def tidy(raw: str, a_name: Callable[[str], bool] = lambda _: False, *, shouted: bool = False) -> str | None:
    """The name without the words around it that belong to the sentence, or None if nothing is left. Capitals mark an
    acronym ("ASK", "IT") unless the line is ``shouted``, all in capitals."""

    def acronym(word: str) -> bool:
        return word.isupper() and len(word) > 1 and not shouted and (word == "IT" or word.casefold() not in _GRAMMAR)

    words = raw.split(" ")
    while words and (first := words[0].casefold()) in _AROUND | _MAYBE:
        rest = " ".join(words[1:])
        if words[0] == "IT" and acronym("IT"):
            break
        if (first in _MAYBE or acronym(words[0])) and not (rest and a_name(rest)):
            break
        words.pop(0)
        if first in _PARTS and words and words[0].isdigit():
            words.pop(0)
    onward = next((i for i, w in enumerate(words) if i and w.casefold() in _ONWARD), len(words))
    words = _TRAILING.sub("", " ".join(words[:onward])).split(" ")
    while words and (words[-1].casefold() in _GRAMMAR | _PARTS) and not acronym(words[-1]):
        words.pop()
    if len(words) > 2 and words[-1].isdigit() and words[-2].casefold() in _PARTS:
        words = words[:-2]
    if len(words) > NAME_WORDS or all(w.isdigit() for w in words):
        return None
    name = " ".join(words)
    return name if len(name) > 1 else None


def _apart(raw: str) -> list[str]:
    """``Orbit/Zephyr`` is two names; ``T/S`` is one."""
    parts = raw.split("/")
    return parts if len(parts) > 1 and all(len(p) > 2 for p in parts) else [raw]


def _snippet(text: str, start: int, end: int, name: str) -> str:
    """The sentence around a match, cut to fit around the name."""
    left = max(text.rfind(c, 0, start) for c in ".\n") + 1
    right = min((i for i in (text.find(c, end) for c in ".\n") if i >= 0), default=len(text))
    sentence = " ".join(text[left:right].split())
    if len(sentence) <= SNIPPET:
        return sentence
    at = start + max(_spaced(text[start:end]).find(name), 0)
    left = max(left, at - SNIPPET // 2)
    return f"… {' '.join(text[left : min(right, left + SNIPPET)].split())} …"


def _definitions(text: str) -> Iterable[tuple[str, str]]:
    """``Case Entry System (CES)``: the full name and its short one, when the initials agree."""
    for match in _DEFINED.finditer(text):
        words, short = _spaced(match[1]).split(" "), match[2]
        for first in range(len(words)):
            full = words[first:]
            if full[0][0].isupper() and "".join(w[0] for w in full if w[0].isupper()).casefold() == short.casefold():
                yield " ".join(full), short
                break


@dataclass(frozen=True)
class _Taken:
    name: str
    ordinary: bool = False  # the documents also write it in lower case, as a plain word


@dataclass(frozen=True)
class _Use:
    taken: _Taken
    use: str
    strength: str
    start: int
    end: int


def _uses(text: str, accept: Callable[[str, str, bool, bool], list[_Taken]]) -> Iterable[_Use]:
    """Each use of a name ``accept`` takes: it gets the name as written, the cue's strength and whether the line is
    all in capitals."""
    for use, strength, cue in BESIDE:
        for m in cue.finditer(text):
            before = m.end() != m.end("name")  # "the X system": the name comes first
            names, end = accept(m["name"], strength, m[0].isupper(), before), m.end()
            # "log in to X and Y"; what a name is called comes after it, so there is nothing to follow
            while names and not before and (more := _MORE.match(text, end)):
                also = accept(more["name"], strength, more["name"].isupper() and m[0].isupper(), False)
                names, end = names + also, more.end()
                if not also:
                    break
            yield from (_Use(name, use, strength, m.start(), end) for name in names)
    for use, verb, place in LATER:
        said: set[tuple[_Taken, int]] = set()  # two verbs of one sentence reach the same place
        for v in verb.finditer(text):
            stop = _STOP.search(text, v.end())
            for m in place.finditer(text, v.end(), stop.start() if stop else len(text)):
                if m.start("name") > v.end() + REACH:
                    break
                for name in accept(m["name"], WEAK, text[v.start() : m.end()].isupper(), False):
                    if (name, m.start()) not in said:
                        said.add((name, m.start()))
                        yield _Use(name, use, WEAK, v.start(), m.end())
    for called, such_as, after in LISTS:
        for listed, strength in ((such_as, STRONG), (after, called)):
            use = LISTED if strength == STRONG else AN_APPLICATION
            for m in listed.finditer(text):
                items = re.split(_AND, m["names"])
                if len(items) > 1 or listed is such_as:
                    taken = [n for i in items for n in accept(i, strength, m[0].isupper(), listed is after)]
                    yield from (_Use(name, use, strength, *m.span()) for name in taken)


class _Reader:
    """What the documents say of every name: where it is used, how it is spelled, what it is short for."""

    def __init__(self, sources: Sequence[Source], known: Sequence[Known]) -> None:
        self.texts = list(_sections(sources))
        self.words = Words(text for _, text in self.texts)
        self.known = {name_key(alias): name_key(k.name) for k in known for alias in (k.name, *k.aliases)}
        self.seen: dict[str, _Seen] = defaultdict(_Seen)
        self.ordinary: dict[str, _Seen] = defaultdict(_Seen)  # plain words the text calls a system
        self.spellings: dict[str, Counter[str]] = defaultdict(Counter)
        self.full_names: dict[str, set[str]] = defaultdict(set)  # a short name's key -> its full names' keys
        self.masked = 0
        for k in known:
            for alias in (k.name, *k.aliases):
                self.spellings[name_key(alias)][alias] += 1
        for source, text in self.texts:
            self._read(source, text)

    def _read(self, source: Source, text: str) -> None:
        self.masked += sum(1 for _ in _MASKED.finditer(text))
        for full, short in _definitions(text):
            self.full_names[name_key(short)].add(name_key(full))
            self.spellings[name_key(full)][full] += 1
            self.spellings[name_key(short)][short] += 1
        for u in _uses(text, self._accept):
            name = u.taken.name
            key = name_key(name)
            self.spellings[key][name] += 1
            found = (self.ordinary if u.taken.ordinary else self.seen)[key]
            found.uses[u.use] += 1
            if u.strength == STRONG:
                found.strong.add(source.id)
            elif key in self.known or self.words.a_name(name):
                found.weak.add(source.id)
            found.examples.append(Example(u.use, u.strength, source, _snippet(text, u.start, u.end, name)))

    def _accept(self, raw: str, strength: str, shouted: bool, before: bool) -> list[_Taken]:
        if name_key(raw) in self.known or WRAP not in raw:
            return self._taken(_spaced(raw), strength, shouted)
        taken = self._taken(self.words.unwrapped(raw, before), strength, shouted)
        if before and all(t.ordinary for t in taken):
            # "QTRX" as a heading, and "Feeder system for…" under it
            above = self._taken(raw.split(WRAP)[0], strength, shouted)
            return [t for t in above if self.words.a_name(t.name, shouted=shouted)] or taken
        return taken

    def _taken(self, raw: str, strength: str, shouted: bool) -> list[_Taken]:
        return [taken for part in self._parts(raw) if (taken := self._name(part, strength, shouted))]

    def _parts(self, raw: str) -> list[str]:
        return [raw] if name_key(raw) in self.known else _apart(raw)

    def _name(self, raw: str, strength: str, shouted: bool) -> _Taken | None:
        if name_key(raw) in self.known:
            return _Taken(raw)
        name = tidy(
            raw, lambda rest: name_key(rest) in self.known or self.words.a_name(rest, shouted=shouted), shouted=shouted
        )
        if name is None:
            return None
        if name_key(name) in self.known or self.words.a_name(name, shouted=shouted):
            return _Taken(name)
        # Ordinary words need the text to call them a system, or at least to be a phrase of their own
        if " " in name and not shouted and (strength == STRONG or self.words.a_phrase(name)):
            return _Taken(name)
        return _Taken(name, ordinary=True) if strength == STRONG else None

    def homes(self) -> dict[str, str]:
        """The names listed under another: an alias, a full name, a page of a system."""
        home = dict(self.known)
        for short, fulls in self.full_names.items():
            if self.several(short):
                continue  # left apart, and said so
            for full in sorted(fulls):
                bare = name_key(_A_SYSTEM.sub("", self.spelled(full)))
                if full not in home and bare in home:
                    home[full] = home[bare]
                if full in home and short not in home:
                    home[short] = home[full]
                else:
                    home.setdefault(full, home.get(short, short))
        # "Foo System" is known, or defined: "Foo" is the same one
        for key in list(home):
            for spelling in self.spellings[key]:
                home.setdefault(name_key(_A_SYSTEM.sub("", spelling)), home[key])
        for key in sorted(self.seen, key=len):
            words = self.spelled(key).split(" ")
            for size in range(1, len(words)):
                start = name_key(" ".join(words[:size]))
                pages = all(w.casefold() in _PAGES for w in words[size:])
                if key not in home and pages and (start in home or (start in self.seen and self.seen[start].clear)):
                    home[key] = home.get(start, start)
        return home

    def several(self, short: str) -> tuple[str, ...]:
        """The full names of a short one that stands for more than one thing. A plural isn't another thing."""
        things = {full.removesuffix("s"): full for full in sorted(self.full_names.get(short, ()), reverse=True)}
        return tuple(sorted(self.spelled(full) for full in things.values())) if len(things) > 1 else ()

    def an_acronym(self, key: str) -> bool:
        """Written "CARE", and "Care" is an ordinary word in these documents: only the capitals are the name."""
        one_word = [n for n in self.spellings[key] if n.isupper() and " " not in n and len(n) > 1]
        return bool(one_word) and not self.words.a_name(one_word[0].capitalize())

    def spelled(self, key: str) -> str:
        names = self.spellings[key]
        if self.an_acronym(key):
            names = Counter({n: count for n, count in names.items() if n.isupper()})
        return max(names, key=lambda n: (names[n], n))

    def count(self, names: Mapping[str, str]) -> tuple[Counter[str], dict[str, dict[str, set[str]]]]:
        """Every mention of the names, however it is worded or punctuated. ``names``: a spelling to the key it is
        listed under. A name starts with a capital or a figure, and one only ever written in capitals ("CARE") isn't
        the word ("Care")."""
        listed = {name_key(n): key for n, key in names.items()}
        mixed = {key for n in names if not n.isupper() and not self.an_acronym(key := name_key(n))}
        starts = {k[:2] for k in listed}
        longest = max((len(_TOKEN.findall(n)) for n in names), default=1) + 1  # "Pay Lens" for PayLens
        mentions: Counter[str] = Counter()
        where: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        for source, words in ((s, _TOKEN.findall(part)) for s, text in self.texts for part in _BREAK.split(text)):
            i = 0
            while i < len(words):
                step, first = 1, words[i]
                if not first.islower() and name_key(" ".join(words[i : i + 2]))[:2] in starts:
                    for size in range(min(longest, len(words) - i), 0, -1):
                        written = " ".join(words[i : i + size])
                        found = name_key(written)
                        if found in listed and (found in mixed or written.isupper()):
                            mentions[listed[found]] += 1
                            where[listed[found]][source.kind].add(source.document_id)
                            step = size
                            break
                i += step
        return mentions, where


def _examples(seen: _Seen) -> tuple[Example, ...]:
    """The clearest first, each from a different document."""
    chosen: list[Example] = []
    for example in sorted(seen.examples, key=lambda e: (e.strength != STRONG, e.source.kind != "procedures")):
        if all(example.source.id != c.source.id for c in chosen):
            chosen.append(example)
        if len(chosen) == EXAMPLES:
            break
    return tuple(chosen)


def find(sources: Sequence[Source], known: Sequence[Known] = ()) -> Found:
    reader = _Reader(sources, known)
    home = reader.homes()
    by_key = {name_key(k.name): k for k in known}
    grouped: dict[str, _Seen] = {key: _Seen() for key in by_key}  # listed whenever a document names it
    for key, found in reader.seen.items():
        grouped.setdefault(home.get(key, key), _Seen()).merge(found)
    plain = set()
    for key, found in reader.ordinary.items():
        at = home.get(key, key)
        if at not in grouped:
            plain.add(at)
        grouped.setdefault(at, _Seen()).merge(found)
    written: dict[str, set[str]] = defaultdict(set)
    for key, names in reader.spellings.items():
        if home.get(key, key) in grouped:
            written[home.get(key, key)] |= set(names)
    mentions, where = reader.count({n: key for key, names in written.items() for n in names})

    shorts: dict[str, list[str]] = defaultdict(list)
    for short in sorted(reader.full_names):
        shorts[home.get(short, short)].append(short)

    def candidate(key: str, found: _Seen) -> Candidate:
        name = by_key[key].name if key in by_key else reader.spelled(key)
        return Candidate(
            name=name,
            also=tuple(sorted(written[key] - {name})),
            stands_for=tuple(full for short in shorts[key] for full in reader.several(short)),
            clear=found.clear,
            known=by_key[key].status or "known" if key in by_key else None,
            mentions=mentions[key],
            documents={kind: len(documents) for kind, documents in sorted(where[key].items())},
            uses=dict(found.uses.most_common()),
            examples=_examples(found),
            proper=reader.words.proper(name),
        )

    candidates = [candidate(key, found) for key, found in grouped.items() if mentions[key] and key not in plain]
    left_out = [LeftOut(candidate(key, grouped[key]), ORDINARY_WORD) for key in plain if mentions[key]]
    documents = Counter(kind for kind, _ in {s.id for s in sources})
    unseen = tuple(sorted(k.name for k in known if not mentions[name_key(k.name)]))
    return Found(_ranked(candidates), _ranked_out(left_out), len(sources), documents, reader.masked, unseen)


def _rank(c: Candidate) -> tuple:
    return not c.clear, -c.document_count, -c.mentions, c.name.casefold()


def _ranked(candidates: Iterable[Candidate]) -> tuple[Candidate, ...]:
    return tuple(sorted(candidates, key=_rank))


def _ranked_out(left_out: Iterable[LeftOut]) -> tuple[LeftOut, ...]:
    return tuple(sorted(left_out, key=lambda o: (not o.check, _rank(o.candidate))))


def _bare(name: str) -> str:
    return name_key(_TRAILING.sub("", name))


def _names_of(c: Candidate) -> Iterable[str]:
    """What it is called, and its other names; a page of it isn't one."""
    yield _bare(c.name)
    yield from (_bare(n) for n in c.also if not name_key(n).startswith(name_key(c.name)))


def prune(found: Found, not_systems: Sequence[NotSystem]) -> Found:
    """``found`` without the names on the list. They are kept apart with the reason, never dropped. A system we
    already know stays, and so does a name with a word that isn't listed: "CM Vault", with only "CM" listed."""
    whole = {_bare(n.term): n for n in not_systems if n.whole}
    words = {name_key(n.term): n for n in not_systems if not n.whole}
    kept, left_out = [], list(found.left_out)
    for c in found.candidates:
        parts = [name_key(w) for w in re.split(r"[ \-/]", c.name) if name_key(w)]
        if c.known is not None:
            kept.append(c)
        elif rule := next((whole[n] for n in _names_of(c) if n in whole), None):
            left_out.append(LeftOut(c, rule.why or "on the list"))
        elif all(w in words or w.isdigit() for w in parts):
            whys = dict.fromkeys(words[w].why or "on the list" for w in parts if w in words)
            left_out.append(LeftOut(c, "; ".join(whys)))
        else:
            # "American Express Website": only listed words made it a name, so being sent there isn't enough
            borrowed = not c.called and all(name_key(w) in words for w in c.proper)
            kept.append(replace(c, clear=c.clear and not borrowed))
    return replace(found, candidates=_ranked(kept), left_out=_ranked_out(left_out))
