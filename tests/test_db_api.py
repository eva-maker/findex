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
