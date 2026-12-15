"""Redacting an article (LDR-0050), as procedure documents are: the gateway masker for PII, no word list
(reference text: a word list would only remove terms it needs). An article that can't be redacted is
reported and left out, never kept unredacted. URLs are kept as they are: help-center addresses carry
no customer data.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from cfr_v2.intake.redaction import REDACTION_VERSION, Masker, ProfanityFilter, RedactionRejectedError, redact

from .articles import Article, ArticleSection

_NO_WORDS = ProfanityFilter()


@dataclass(frozen=True)
class RedactedSection:
    section: ArticleSection  # its title and text, redacted
    pii_masked: int


@dataclass(frozen=True)
class RedactedArticle:
    article: Article  # its title and sections, redacted
    sections: tuple[RedactedSection, ...]
    redaction_version: str

    @property
    def pii_masked(self) -> int:
        return sum(s.pii_masked for s in self.sections)


def redaction_version(masker: Masker) -> str:
    return f"{REDACTION_VERSION}+{masker.version}"


def redact_article(article: Article, masker: Masker) -> RedactedArticle:
    """``RedactionRejectedError`` (its reason a fixed word) when any part can't be redacted."""

    def clean(text: str, part: str) -> tuple[str, int]:
        if not text:
            return text, 0
        result = redact(text, interaction_id=f"{article.source_sha256}:{part}", masker=masker, profanity=_NO_WORDS)
        return result.text, len(result.map.spans)

    title, _ = clean(article.title, "title")
    sections = []
    for number, section in enumerate(article.sections):
        section_title, _ = clean(section.title, f"{number}:title")
        text, masked = clean(section.text, f"{number}:text")
        sections.append(RedactedSection(replace(section, title=section_title, text=text), masked))
    redacted = replace(article, title=title, sections=tuple(s.section for s in sections))
    return RedactedArticle(redacted, tuple(sections), redaction_version(masker))


__all__ = ["RedactedArticle", "RedactedSection", "RedactionRejectedError", "redact_article", "redaction_version"]
