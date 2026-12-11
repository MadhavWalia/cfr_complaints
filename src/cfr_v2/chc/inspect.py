"""What a folder of articles holds, in numbers and file names only (LDR-0050): safe to share.

Read without redacting: nothing is printed but counts, category names and the names of files that
aren't articles or repeat another article's URL. Answers whether an export still matches V1's
format before a snapshot is taken.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from cfr_v2.procedures.extract import MAX_SECTION_CHARS

from .articles import Article, NotAnArticleError


@dataclass
class ArticleReport:
    articles: int = 0
    sections: int = 0  # parts, as stored: a long section counts once per part
    characters: int = 0
    without_url: int = 0
    without_text: list[str] = field(default_factory=list)  # file paths
    not_articles: list[str] = field(default_factory=list)  # why, by file name
    repeated_urls: list[str] = field(default_factory=list)  # file paths whose URL another file has
    split_sections: int = 0  # sections cut into parts
    longest_section: int = 0
    categories: Counter[str] = field(default_factory=Counter)

    def as_dict(self) -> dict:
        return {
            "articles": self.articles,
            "sections": self.sections,
            "characters": self.characters,
            "without_url": self.without_url,
            "without_text": self.without_text,
            "not_articles": self.not_articles,
            "repeated_urls": self.repeated_urls,
            "split_sections": self.split_sections,
            "longest_section": self.longest_section,
            "section_limit": MAX_SECTION_CHARS,
            "categories": dict(self.categories.most_common()),
        }


def inspect_articles(found: Iterable[Article | NotAnArticleError]) -> ArticleReport:
    report = ArticleReport()
    seen: dict[str, str] = {}
    for item in found:
        if isinstance(item, NotAnArticleError):
            report.not_articles.append(str(item))
            continue
        report.articles += 1
        report.categories[item.category or "(no category)"] += 1
        if item.url is None:
            report.without_url += 1
        elif item.url in seen:
            report.repeated_urls.append(item.path)
        else:
            seen[item.url] = item.path
        if not item.sections:
            report.without_text.append(item.path)
        report.sections += len(item.sections)
        report.characters += item.characters
        report.split_sections += sum(1 for s in item.sections if s.part == 2)
        report.longest_section = max([report.longest_section, *(len(s.text) for s in item.sections)])
    return report
