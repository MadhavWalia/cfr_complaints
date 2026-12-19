"""The intake queries are read from outside the repository, and only as pinned (LDR-0059)."""

from __future__ import annotations

import shutil

import pytest

from cfr_v2.intake import BigQueryCaseSource, IntakeSettings, IntakeSqlError, case_query_sql, source
from cfr_v2.intake.__main__ import main


@pytest.fixture
def folder(made_up_sql, tmp_path, monkeypatch):
    """A folder of one's own, as CFR_INTAKE_SQL_DIR names it."""
    shutil.copytree(made_up_sql, tmp_path / "sql")
    monkeypatch.setattr(source, "DEFAULT_SQL_DIR", tmp_path / "nowhere")
    monkeypatch.setenv("CFR_INTAKE_SQL_DIR", str(tmp_path / "sql"))
    return tmp_path / "sql"


def _edit(path) -> None:
    path.write_text(path.read_text().replace("example-project", "example-SECRET"))


def test_the_folder_comes_from_the_environment(folder):
    assert IntakeSettings.from_env().sql_dir == folder
    assert IntakeSettings.from_env({"CFR_INTAKE_SQL_DIR": ""}).sql_dir == IntakeSettings.sql_dir
    assert BigQueryCaseSource(client=object(), sql_dir=folder).sql == case_query_sql(
        with_baseline=True, directory=folder
    )


@pytest.mark.parametrize("name", ["current_cases.sql", "lumi_baseline.sql"])
def test_a_missing_or_changed_query_is_refused_without_showing_it(folder, name):
    _edit(folder / name)
    with pytest.raises(IntakeSqlError, match=name) as changed:
        BigQueryCaseSource(client=object(), sql_dir=folder)
    assert "SECRET" not in str(changed.value)
    (folder / name).unlink()
    with pytest.raises(IntakeSqlError, match="CFR_INTAKE_SQL_DIR"):
        BigQueryCaseSource(client=object(), sql_dir=folder)


def test_the_real_queries_are_the_pinned_ones(private_sql):
    """After an edit this fails until SQL_SHA256 is updated: do that last, once the other tests pass."""
    assert case_query_sql(with_baseline=True)


def test_cases_alone_need_no_baseline_query(folder):
    (folder / "lumi_baseline.sql").unlink()
    assert BigQueryCaseSource(client=object(), sql_dir=folder, with_baseline=False).sql


def test_line_endings_and_a_last_newline_dont_matter(folder):
    path = folder / "current_cases.sql"
    path.write_bytes(path.read_text().strip().replace("\n", "\r\n").encode())
    assert case_query_sql(directory=folder)


def test_print_sql_shows_a_changed_query_and_says_intake_would_refuse_it(folder, capsys):
    assert main(["--print-sql"]) == 0
    assert "NOT WHAT INTAKE RUNS" not in capsys.readouterr().out
    _edit(folder / "current_cases.sql")
    assert main(["--print-sql"]) == 0
    first, rest = capsys.readouterr().out.split("\n", 1)
    assert first.startswith("-- NOT WHAT INTAKE RUNS") and "example-SECRET" in rest
    (folder / "current_cases.sql").unlink()
    assert main(["--print-sql"]) == 2
    assert "kept outside the repository" in capsys.readouterr().err


def test_intake_stops_before_it_touches_anything(folder, monkeypatch, capsys):
    monkeypatch.setenv("GCP_PROJECT_ID", "p")
    monkeypatch.setenv("GCP_SERVICE_ACCOUNT_JSON", "{}")
    monkeypatch.setattr("cfr_v2.intake.__main__.init_telemetry", lambda **_: None)
    monkeypatch.setattr("cfr_v2.intake.__main__.shutdown_telemetry", lambda: None)
    monkeypatch.setattr("cfr_v2.intake.__main__.S3ArtifactStore", lambda *_: pytest.fail("reached the store"))
    _edit(folder / "current_cases.sql")
    with pytest.raises(SystemExit) as stopped:
        main(["--start-date", "2026-09-01", "--end-date", "2026-09-02"])
    assert stopped.value.code == 2 and "isn't the version" in capsys.readouterr().err
