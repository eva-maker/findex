"""Спільні фікстури: маленький корпус із трьох книжок і індекс, збудований з нього.

Усе в пам'яті або в tmp_path: без мережі й без реального корпусу з data/.
"""

from pathlib import Path

import pytest

from findex.corpus import Document
from findex.index import build_index, index_documents
from findex.models import Index

# Три «книжки» з передбачуваним вмістом. Номери doc_id = порядок за іменем файлу.
TINY_TEXTS: dict[str, str] = {
    "a.txt": "The cat sat. The cat ran.",  # cat x2, sat, ran, the x2
    "b.txt": "A dog and a cat.",  # dog, cat
    "c.txt": "The old man and the sea. The old man.",  # old man x2, sea
}


@pytest.fixture
def tiny_corpus(tmp_path: Path) -> Path:
    """Каталог із трьома .txt-файлами."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name, text in TINY_TEXTS.items():
        (corpus / name).write_text(text, encoding="utf-8")
    return corpus


@pytest.fixture
def tiny_docs() -> list[Document]:
    return [Document(Path(name), text) for name, text in TINY_TEXTS.items()]


@pytest.fixture
def tiny_index(tiny_docs: list[Document]) -> Index:
    """Індекс без позицій, збудований у пам'яті."""
    return index_documents(tiny_docs)


@pytest.fixture
def tiny_index_pos(tiny_docs: list[Document]) -> Index:
    return index_documents(tiny_docs, positions=True)


@pytest.fixture
def tiny_index_file(tiny_corpus: Path, tmp_path: Path) -> Path:
    """Збережений на диск індекс з позиціями (для CLI-тестів)."""
    from findex.serialize import save_index

    path = tmp_path / "tiny.bin"
    save_index(build_index(tiny_corpus, positions=True), path)
    return path


# --- database fixtures ---------------------------------------------------------------------------
# Tests use a throwaway SQLite file by default (fast, no setup). Set TEST_DATABASE_URL to run the same
# tests against PostgreSQL, as CI does; the schema there is dropped and recreated for every test.


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def _reset_schema(url: str) -> None:
    from sqlalchemy import text

    from findex.db.models import Base
    from findex.db.session import make_engine

    engine = make_engine(url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.execute(text("DROP TABLE IF EXISTS alembic_version"))
    await engine.dispose()


@pytest.fixture
def empty_database_url(tmp_path: Path) -> str:
    """A database URL with no tables at all (for migration tests)."""
    import asyncio
    import os

    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        return f"sqlite+aiosqlite:///{tmp_path / 'test.db'}"
    asyncio.run(_reset_schema(url))
    return url


@pytest.fixture
def database_url(empty_database_url: str) -> str:
    """A database URL with the schema created from the models."""
    import asyncio

    from findex.db.models import Base
    from findex.db.session import make_engine

    async def create() -> None:
        engine = make_engine(empty_database_url)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        await engine.dispose()

    asyncio.run(create())
    return empty_database_url
