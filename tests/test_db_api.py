"""/api/v1 endpoints and search logging, end to end through the app's lifespan and a real database."""

import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from findex.web.app import create_app
from findex.web.settings import Settings


def make_settings(**values: object) -> Settings:
    # _env_file=None: tests must not depend on a developer's .env
    return Settings(_env_file=None, **values)  # pyright: ignore[reportCallIssue, reportArgumentType]


@pytest.fixture
def api(tiny_index_file: Path, tiny_corpus: Path, database_url: str) -> Iterator[TestClient]:
    settings = make_settings(
        index_path=tiny_index_file,
        corpus_dir=tiny_corpus,
        database_url=database_url,
    )
    with TestClient(create_app(settings)) as client:
        yield client


def create(api: TestClient, title: str, content: str) -> dict[str, object]:
    response = api.post("/api/v1/documents", json={"title": title, "content": content})
    assert response.status_code == 201, response.text
    return response.json()


def test_health_reports_database(api: TestClient) -> None:
    assert api.get("/health").json() == {"status": "ok", "database": "ok"}


def test_document_crud(api: TestClient) -> None:
    doc = create(api, "Chess", "The machine played chess against a grandmaster.")
    assert doc["source"] == "api"
    assert doc["token_count"] == 7
    assert "content" not in doc

    detail = api.get(f"/api/v1/documents/{doc['id']}").json()
    assert detail["content"] == "The machine played chess against a grandmaster."

    assert api.delete(f"/api/v1/documents/{doc['id']}").status_code == 204
    assert api.get(f"/api/v1/documents/{doc['id']}").status_code == 404
    assert api.delete(f"/api/v1/documents/{doc['id']}").status_code == 404


def test_duplicate_document_is_409(api: TestClient) -> None:
    first = create(api, "A", "same content")
    response = api.post("/api/v1/documents", json={"title": "B", "content": "same content"})
    assert response.status_code == 409
    assert f"id={first['id']}" in response.json()["detail"]


def test_list_documents_pagination(api: TestClient) -> None:
    for i in range(3):
        create(api, f"doc {i}", f"content {i}")
    page = api.get("/api/v1/documents", params={"limit": 2, "offset": 1}).json()
    assert page["total"] == 3
    assert (page["limit"], page["offset"]) == (2, 1)
    assert [d["title"] for d in page["items"]] == ["doc 1", "doc 2"]


@pytest.mark.parametrize(
    "payload",
    [{"title": "", "content": "x"}, {"title": "x", "content": ""}, {"title": "x"}, {}],
)
def test_invalid_document_is_422(api: TestClient, payload: dict[str, str]) -> None:
    assert api.post("/api/v1/documents", json=payload).status_code == 422


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 101}, {"offset": -1}])
def test_invalid_pagination_is_422(api: TestClient, params: dict[str, int]) -> None:
    assert api.get("/api/v1/documents", params=params).status_code == 422


def wait_for_analytics(api: TestClient, expected_total: int) -> list[dict[str, object]]:
    # Search logging runs as a background task after the response; give it a moment.
    deadline = time.monotonic() + 5
    while True:
        stats = api.get("/api/v1/analytics/top-queries").json()
        if sum(int(s["count"]) for s in stats) >= expected_total or time.monotonic() > deadline:
            return stats
        time.sleep(0.05)


def test_searches_are_logged_for_analytics(api: TestClient) -> None:
    api.get("/search", params={"q": "cat"})
    api.get("/search", params={"q": "CAT"})
    api.get("/search", params={"q": "cat", "page": 2})  # pagination is not a new search
    api.get("/", params={"q": "zebra"})  # the HTML page is logged too
    api.get("/search", params={"q": "(broken"})  # 400: not logged

    stats = wait_for_analytics(api, expected_total=3)

    assert [(s["query"], s["count"]) for s in stats] == [("cat", 2), ("zebra", 1)]
    assert stats[1]["zero_result_rate"] == 1.0


def test_api_without_database_is_503(tiny_index_file: Path, tiny_corpus: Path) -> None:
    settings = make_settings(index_path=tiny_index_file, corpus_dir=tiny_corpus)
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/v1/documents").status_code == 503
        assert client.get("/api/v1/analytics/top-queries").status_code == 503
        assert client.get("/search", params={"q": "cat"}).status_code == 200


def test_search_survives_database_outage(tiny_index_file: Path, tiny_corpus: Path) -> None:
    settings = make_settings(
        index_path=tiny_index_file,
        corpus_dir=tiny_corpus,
        database_url="postgresql://nobody@127.0.0.1:1/nothing",
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/search", params={"q": "cat"}).status_code == 200
        assert client.get("/health").json() == {"status": "ok", "database": "unavailable"}


# --- INDEX_SOURCE=database: documents stored through the API are searchable --------------------


@pytest.fixture
def live_api(database_url: str) -> Iterator[TestClient]:
    settings = make_settings(
        index_source="database", database_url=database_url, index_sync_interval=0.05
    )
    with TestClient(create_app(settings)) as client:
        yield client


def search_ids(client: TestClient, query: str) -> list[int]:
    response = client.get("/search", params={"q": query})
    assert response.status_code == 200, response.text
    return [int(hit["doc_id"]) for hit in response.json()["results"]]


def test_document_is_searchable_right_after_create_and_gone_after_delete(
    live_api: TestClient,
) -> None:
    assert search_ids(live_api, "grandmaster") == []
    doc = create(live_api, "Chess Machine", "The machine beat a grandmaster at chess.")

    results = live_api.get("/search", params={"q": "grandmaster"}).json()["results"]
    assert [(r["doc_id"], r["title"]) for r in results] == [(doc["id"], "Chess Machine")]
    assert "grandmaster" in results[0]["snippet"]

    view = live_api.get(f"/docs/{doc['id']}").json()
    assert view["title"] == "Chess Machine"
    assert view["text"] == "The machine beat a grandmaster at chess."
    page = live_api.get(f"/doc/{doc['id']}")
    assert page.status_code == 200 and "beat a grandmaster" in page.text

    assert live_api.delete(f"/api/v1/documents/{doc['id']}").status_code == 204
    assert search_ids(live_api, "grandmaster") == []
    assert live_api.get(f"/docs/{doc['id']}").status_code == 404


def test_existing_documents_are_loaded_at_startup(tiny_corpus: Path, database_url: str) -> None:
    from typer.testing import CliRunner

    from findex.cli import app as cli

    imported = CliRunner().invoke(
        cli, ["db", "import", str(tiny_corpus), "--database-url", database_url]
    )
    assert imported.exit_code == 0, imported.output
    settings = make_settings(index_source="database", database_url=database_url)
    with TestClient(create_app(settings)) as client:
        assert client.get("/stats").json()["doc_count"] == 3
        results = client.get("/search", params={"q": '"old man"'}).json()["results"]
        assert [r["title"] for r in results] == ["c"]  # phrase queries work: positions are indexed


def test_changes_reach_other_workers(database_url: str) -> None:
    def worker() -> TestClient:
        return TestClient(
            create_app(
                make_settings(
                    index_source="database", database_url=database_url, index_sync_interval=0.05
                )
            )
        )

    with worker() as first, worker() as second:
        doc = create(first, "Note", "zeppelins over the harbour")
        deadline = time.monotonic() + 5
        while search_ids(second, "zeppelins") != [doc["id"]]:
            assert time.monotonic() < deadline, "the second worker never saw the new document"
            time.sleep(0.05)


def test_settings_validate_the_index_source(tmp_path: Path) -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="DATABASE_URL is required"):
        make_settings(index_source="database")
    with pytest.raises(ValidationError, match="INDEX_PATH is required"):
        make_settings(index_source="file")
    assert (
        make_settings(index_source="database", database_url="sqlite+aiosqlite://").index_path
        is None
    )
