# Stage 1: build the environment from uv.lock and index the small sample corpus.
FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim AS builder
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app

# Dependencies first: this layer stays cached until uv.lock changes.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project

# Then the code itself.
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

# The index is built during the image build; it is not in the repository (*.bin is ignored).
COPY sample_corpus ./corpus
RUN .venv/bin/findex index corpus --out index.bin --executor serial --positions

# Vectors for semantic search: the model (~90 MB) is downloaded here, at build time, not at startup.
RUN .venv/bin/findex embed index.bin --corpus corpus --out embeddings.npz --cache models

# Stage 2: a slim runtime image without uv or build tools.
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

# Semantic mode is off by default (512 MB on the Render free tier may not be enough).
# Enable it with EMBEDDINGS_PATH=/app/embeddings.npz and EMBEDDING_CACHE=/app/models
# in the service settings, no code change needed: vectors and model are already in the image.

# PORT comes from the platform (Render, Railway); 8000 locally. exec, so SIGTERM reaches uvicorn
# and the lifespan shutdown can run.
CMD ["sh", "-c", "exec findex serve --host 0.0.0.0 --port ${PORT:-8000} --workers ${WEB_CONCURRENCY:-1}"]
