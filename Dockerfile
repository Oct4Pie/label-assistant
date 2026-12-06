FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.21 /uv /usr/local/bin/uv
WORKDIR /app
ADD --chmod=0644 https://truststore.pki.rds.amazonaws.com/global/global-bundle.pem /app/aws-rds-ca.pem
COPY pyproject.toml uv.lock ./
ARG EXTRAS=""
RUN uv sync --locked --no-dev $EXTRAS && useradd --uid 10001 --create-home app
COPY labelqa labelqa
COPY scripts scripts
COPY data data
RUN .venv/bin/python -m scripts.bootstrap --output /app/data/sample.json
USER app
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "labelqa.web:app", "--host", "0.0.0.0", "--port", "8000"]
