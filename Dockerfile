FROM ghcr.io/astral-sh/uv:python3.13-trixie-slim

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_NO_DEV=1

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-install-project

COPY src ./src
COPY data ./data
COPY evals ./evals
RUN uv sync --locked

# Bake the two retrieval models (56 MB) and the vectors into the image, so a container starts offline.
RUN uv run evals/run.py --retrieval-only

RUN useradd --create-home app && mkdir -p logs && chown -R app .cache logs
USER app

# The language model runs outside: Ollama on the host, or your own provider with the variables of .env.example.
ENV OLLAMA_BASE_URL=http://host.docker.internal:11434/v1
EXPOSE 8000
HEALTHCHECK CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"]
CMD ["uv", "run", "--no-sync", "visa-rag", "serve", "--host", "0.0.0.0"]
