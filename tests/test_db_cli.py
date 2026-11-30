from pathlib import Path

import pytest
from typer.testing import CliRunner

from findex.cli import app

runner = CliRunner()


def test_db_import_adds_documents_once(tiny_corpus: Path, database_url: str) -> None:
    first = runner.invoke(app, ["db", "import", str(tiny_corpus), "--database-url", database_url])
    assert first.exit_code == 0, first.output
    assert "imported 3 documents, skipped 0" in first.output

    again = runner.invoke(app, ["db", "import", str(tiny_corpus), "--database-url", database_url])
    assert again.exit_code == 0
    assert "imported 0 documents, skipped 3" in again.output


def test_db_import_requires_url(tiny_corpus: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    result = runner.invoke(app, ["db", "import", str(tiny_corpus)])
    assert result.exit_code == 1
    assert "DATABASE_URL" in result.output


def test_db_import_missing_directory(tmp_path: Path, database_url: str) -> None:
    result = runner.invoke(
        app, ["db", "import", str(tmp_path / "nope"), "--database-url", database_url]
    )
    assert result.exit_code == 1
