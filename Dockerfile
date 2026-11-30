# Етап 1: збираємо середовище з uv.lock і будуємо індекс з невеликого корпусу.
FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim AS builder
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app

# Спершу лише залежності: цей шар кешується, поки не змінився uv.lock.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project

# Потім сам код.
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

# Індекс будуємо під час збірки образу: у репозиторії його немає (*.bin у .gitignore).
COPY sample_corpus ./corpus
RUN .venv/bin/findex index corpus --out index.bin --executor serial

# Вектори для семантичного пошуку: модель (~90 МБ) качається тут, у збірці, а не при старті.
RUN .venv/bin/findex embed index.bin --corpus corpus --out embeddings.npz --cache models

# Етап 2: легкий образ без uv і без збірки.
FROM python:3.14-slim-bookworm AS runtime
RUN useradd --system --create-home --uid 10001 app
WORKDIR /app
COPY --from=builder /app/.venv ./.venv
COPY --from=builder /app/index.bin ./index.bin
COPY --from=builder /app/embeddings.npz ./embeddings.npz
COPY --from=builder /app/models ./models
COPY --from=builder /app/corpus ./corpus
# Migrations: `alembic upgrade head` runs from /app (docker-compose does it in the `migrate` service).
COPY alembic.ini ./
COPY migrations ./migrations
ENV PATH="/app/.venv/bin:$PATH" \
    INDEX_PATH=/app/index.bin \
    CORPUS_DIR=/app/corpus \
    PYTHONUNBUFFERED=1
USER app
EXPOSE 8000

# Семантичний режим вимкнений за замовчуванням (512 МБ на Render можуть не вистачити).
# Вмикається змінними оточення EMBEDDINGS_PATH=/app/embeddings.npz і EMBEDDING_CACHE=/app/models
# в налаштуваннях сервісу, без зміни коду. Вектори й модель в образі вже лежать.

# PORT дає платформа (Render, Railway); локально — 8000. exec: щоб SIGTERM дійшов до uvicorn
# і lifespan встиг виконати завершення.
CMD ["sh", "-c", "exec findex serve --host 0.0.0.0 --port ${PORT:-8000} --workers ${WEB_CONCURRENCY:-1}"]
