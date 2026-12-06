# FDA Label Assistant

A research tool for people who need to check what an official FDA drug label says. It answers with verbatim excerpts, links to the exact revision and section, and refuses questions when it can’t find supporting text. For research and education only. This tool does not provide medical advice.

[![Running FDA Label Assistant showing a metformin boxed-warning excerpt with a clickable citation](docs/media/answer.png)](docs/media/citation.png)

Click the screenshot to see the cited passage highlighted in the label. Both screenshots were captured from the running app with Playwright.

## Run locally

With Docker and Compose v2.24.4 or newer, run:

```sh
./scripts/demo.sh
```

Open the loopback URL it prints. The first build downloads and verifies a small public openFDA sample. The demo selects excerpts offline and needs no API key. Stop it with `./scripts/demo.sh down`.

## Run the tests

With Docker and [uv](https://docs.astral.sh/uv/) installed, run:

```sh
./scripts/test.sh
```

CI uses the same command. It starts disposable Postgres and OpenSearch services, runs pytest and the golden benchmark, then verifies that the quality gate rejects a deliberately broken prompt.

## Architecture and results

FastAPI and HTMX serve the UI. Postgres stores versioned sections and pgvector embeddings. The service fuses vector and keyword rankings, reranks the passages, and verifies each citation before returning it. OpenSearch and an ONNX reranker are optional. [Design and reproduction commands](docs/DESIGN.md)

On the 168-question benchmark, the default Postgres reranker answered **79 of 96** answerable questions correctly, refused **72 of 72** negative cases, and returned **zero unverifiable citations**. Vector-only answered **72 of 96** correctly. [Measured results](docs/RESULTS.md)

## How this was built

AI coding agents built the service and evaluation. They checked it against pinned openFDA records, real databases, a running browser UI, a deliberately broken prompt, and a CPU-trained LoRA model restored from MLflow and served through ONNX Runtime. [Brief checklist and review findings](docs/REVIEW_GUIDE.md)
