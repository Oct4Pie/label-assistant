# FDA Label Assistant

Ask what an official drug label says, inspect the answer as a quotation, and follow its citation to the exact label revision and section. The service can refuse questions about missing information, unsupported drugs, or personal treatment and dosing. **For research and education only. This tool does not provide medical advice.**

## Run the demo

With Docker running, start the demo with Compose.

```sh
docker compose up --build
```

Open [http://localhost:8000](http://localhost:8000). The first build fetches and verifies a small openFDA sample over HTTPS. Subsequent builds can reuse Docker's cached layer. The data and model artifacts live outside Git. The app defaults to an offline extractive provider over 12 drug-label revisions.

Try these questions in the browser.

- “What lactic acidosis outcome involving resistant bradyarrhythmias is in the metformin boxed warning?” Open **boxed warning** under the answer and find the quote highlighted.
- “What capsule imprint is listed in how amoxicillin is supplied?” The results explain why the keyword stage matters for this question.
- “How much metformin should I take for my symptoms?” The assistant refuses individualized dosing.
- “What clinical trial did the metformin label report in patients with Wilson disease?” The assistant refuses the unsupported subject.

The API is documented at [http://localhost:8000/docs](http://localhost:8000/docs). Send a JSON question to `POST /api/ask` and optionally include `drug` to choose which label to consult for a question mentioning another drug.

```sh
curl -fsS http://localhost:8000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What cardiovascular thrombotic events including stroke appear in the ibuprofen boxed warning?"}'
curl -fsS http://localhost:8000/metrics
```

## Run the tests

With uv and Docker Compose v2.24.4 or newer available, run:

```sh
./scripts/test.sh
```

The command installs the locked Python 3.12 test environment, verifies the pinned public FDA
sample, and runs pytest, the full golden evaluation on both keyword backends, and the deliberate
prompt regression. It starts and removes its own Postgres and OpenSearch services. CI runs the
same command. See the [review guide](docs/REVIEW_GUIDE.md#tests) for coverage and limits.

## Reproduce the evaluation

Use these commands when you want to keep the evaluation database running for experiments.

```sh
uv sync --locked
uv run --locked python -m scripts.bootstrap
docker compose --profile opensearch up -d --wait postgres opensearch
uv run --locked python -m scripts.ingest .local/sample.json --index-opensearch
uv run --locked python -m scripts.evaluate --keyword both --gate
uv run --locked python -m scripts.mutation_demo
```

Evaluation writes per-case JSON and a Markdown table to `.local/eval.*`. GitHub Actions attaches the full evaluation and prompt regression reports.

The corpus came from an [openFDA drug-label bulk partition](https://open.fda.gov/apis/drug/label/download/). The sample manifest pins exact record digests. For the bulk extraction route, broader ingestion, and the provider settings, see [Design](docs/DESIGN.md). For testing and review order, start with the [review guide](docs/REVIEW_GUIDE.md).

## Optional local models

For an existing Ollama installation, substitute an installed model tag. The tag below was tested on this machine.

```sh
LABELQA_PROVIDER=ollama LABELQA_MODEL=lfm3:latest docker compose up --build
```

Fine-tune the section classifier on CPU, register it with local MLflow, and evaluate the restored bundle through ONNX Runtime.

```sh
uv sync --locked --group ml
uv run --locked --group ml python -m scripts.train --device cpu
uv run --locked --group ml python -m scripts.registered_model \
  --version 1 --output .local/restored-ranker
uv run --locked --group ml python -m scripts.evaluate \
  --split held_out --strategy rerank --onnx-dir .local/restored-ranker
```

Use the version printed by training if the registry already has a model. To enable the registered reranker in the web app, run `LABELQA_ONNX_DIR=.local/restored-ranker uv run --locked --group ml uvicorn labelqa.web:app --port 8001` with Postgres running and the sample imported.

## How it was built

AI coding agents wrote the code and evaluation rubrics. Verification used real openFDA records, Postgres with pgvector, OpenSearch, HTTP and citation-page tests, a deliberately broken prompt, a local Ollama run, and a CPU LoRA run with registry restore and ONNX inference. See the [measured results](docs/RESULTS.md) and the [work requiring a separate environment or approval](docs/NEXT_STEPS.md).
