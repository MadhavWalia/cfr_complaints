"""Help-center articles (LDR-0050): V1's JSON read, flattened, split, redacted and inspected. Every
article here is invented."""

from __future__ import annotations

import json

from cfr_v2.chc import __main__ as cli
from cfr_v2.chc.articles import NotAnArticleError, flatten_blocks, read_article, read_articles
from cfr_v2.chc.inspect import inspect_articles
from cfr_v2.chc.redact import redact_article
from cfr_v2.intake.fakes import RegexMasker
from cfr_v2.intake.redaction import PII_TOKEN
from cfr_v2.procedures.extract import MAX_SECTION_CHARS

FEES = {
    "title": "Waiving a late fee",
    "url": "https://help.example.com/fees/late-fee-waiver",
    "sections": [
        {
            "section_title": "When to waive",
            "overview": "Waive the fee once a year.",
            "blocks": [
                {"type": "text", "text": "Check the account first."},
                {"type": "table", "rows": [["Tenure", "Over a year"], ["Product", "Card", "Any"]]},
                {"type": "list", "items": ["Late once", {"text": "Paid since"}]},
                {"step": "Step 1", "blocks": [{"type": "text", "text": "Open the fee screen."}]},
                {"blocks": [{"type": "text", "text": "Nested note."}]},
            ],
        },
        {"section_title": "Revision history", "blocks": [{"type": "text", "text": "v2 by someone"}]},
        {"section_title": "Empty", "blocks": []},
        {"section_title": "Contact", "blocks": [{"type": "text", "text": "Email help@example.com for exceptions."}]},
        {"section_title": "Related links", "blocks": [{"type": "text", "text": "elsewhere"}]},
    ],
}


def _write(folder, path, data):
    target = folder / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return target


def test_blocks_flatten_as_v1_flattened_them():
    text = flatten_blocks(FEES["sections"][0]["blocks"])
    assert text.splitlines() == [
        "Check the account first.",
        "  • Tenure: Over a year",
        "  | Product | Card | Any",
        "  - Late once",
        "  - Paid since",
        "",
        "Step 1:",
        "Open the fee screen.",
        "Nested note.",
    ]


def test_an_article_keeps_its_sections_but_not_the_excluded_or_empty_ones(tmp_path):
    article = read_article(_write(tmp_path, "Fees/late.json", FEES), tmp_path)
    assert (article.title, article.url, article.category, article.path) == (
        "Waiving a late fee", FEES["url"], "Fees", "Fees/late.json",
    )  # fmt: skip
    assert [(s.index, s.title, s.part) for s in article.sections] == [(0, "When to waive", 1), (1, "Contact", 1)]
    assert article.sections[0].text.startswith("Waive the fee once a year.\n\nCheck the account first.")
    assert article.key == FEES["url"] and len(article.source_sha256) == 64
    no_url = read_article(_write(tmp_path, "top.json", {**FEES, "url": "", "category": "Billing"}), tmp_path)
    assert (no_url.key, no_url.category) == ("top.json", "Billing")  # known by its path; its own category


def test_a_long_section_is_cut_between_lines_into_parts(tmp_path):
    paragraph = "A rule to follow. " * 100  # about 1,800 characters
    long = {"title": "Long", "url": "u", "sections": [{"section_title": "Rules", "blocks": [
        {"type": "text", "text": paragraph}, {"type": "text", "text": paragraph}, {"type": "text", "text": paragraph},
        {"type": "text", "text": paragraph}, {"type": "text", "text": paragraph},
    ]}]}  # fmt: skip
    article = read_article(_write(tmp_path, "long.json", long), tmp_path)
    assert [s.part for s in article.sections] == [1, 2] and {s.index for s in article.sections} == {0}
    assert all(len(s.text) <= MAX_SECTION_CHARS for s in article.sections)


def test_files_that_arent_articles_are_named_and_the_rest_still_read(tmp_path):
    _write(tmp_path, "Fees/late.json", FEES)
    _write(tmp_path, "Fees/again.json", {**FEES, "title": "Same URL"})
    _write(tmp_path, "Cards/broken.json", "{not json")
    _write(tmp_path, "Cards/untitled.json", {"url": "x", "sections": []})
    _write(tmp_path, "Cards/blank.json", {"title": "Nothing in it", "url": "y", "sections": []})
    found = list(read_articles(tmp_path))
    assert sum(isinstance(f, NotAnArticleError) for f in found) == 2
    report = inspect_articles(found)
    assert (report.articles, report.without_url, report.split_sections) == (3, 0, 0)
    assert report.repeated_urls == ["Fees/late.json"] or report.repeated_urls == ["Fees/again.json"]
    assert report.without_text == ["Cards/blank.json"]
    assert sorted(report.not_articles) == ["broken.json: not JSON", "untitled.json: no title, so not an article"]
    assert report.categories == {"Fees": 2, "Cards": 1}


def test_an_article_is_redacted_title_and_sections_with_its_masked_values_counted(tmp_path):
    article = read_article(_write(tmp_path, "Fees/late.json", {**FEES, "title": "Fees for Quinn"}), tmp_path)
    redacted = redact_article(article, RegexMasker(names=("Quinn",)))
    assert (
        redacted.article.title == f"Fees for {PII_TOKEN}"
        and "help@example.com" not in redacted.article.sections[1].text
    )
    assert [s.pii_masked for s in redacted.sections] == [0, 1] and redacted.pii_masked == 1
    assert redacted.redaction_version.endswith("+regex-fake-1") and redacted.article.url == FEES["url"]


def test_inspect_prints_numbers_and_the_trial_writes_redacted_text(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "articles"
    _write(folder, "Fees/late.json", FEES)
    assert cli.main(["inspect", str(folder), "--out", str(tmp_path / "inspect.json")]) == 0
    printed = capsys.readouterr().out
    assert "1 articles; 2 sections" in printed and "Fees: 1" in printed and "Check the account" not in printed
    assert json.loads((tmp_path / "inspect.json").read_text())["articles"] == 1
    monkeypatch.setattr(cli, "_masker", lambda: RegexMasker())
    out = tmp_path / "trial"
    assert cli.main(["extract", str(folder), "--out", str(out)]) == 0
    text = (out / "Fees" / "late.md").read_text()
    assert text.startswith("# Waiving a late fee\nSource: https://help.example.com/fees/late-fee-waiver")
    assert "## When to waive" in text and f"{PII_TOKEN} for exceptions" in text and "Revision history" not in text
    assert cli.main(["inspect", str(tmp_path / "nowhere")]) == 2
