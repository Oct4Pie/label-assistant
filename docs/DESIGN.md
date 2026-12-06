# Design

People researching an FDA drug label need evidence they can inspect and quote. The interface answers with label excerpts, links to the exact section and revision, and refuses questions that lack evidence. This is a research and education tool.

```mermaid
flowchart LR
  FDA[openFDA bulk partition] --> Parse[Parse and chunk versioned sections]
  API[openFDA exact-revision lookup] --> Parse
  Parse --> PG[(Postgres and pgvector)]
  PG --> OS[(Optional OpenSearch projection)]
  UI[HTMX UI or REST API] --> Policy[Question policy and drug scope]
  Policy --> Search[Vector and keyword retrieval]
  PG --> Search
  OS --> Search
  Search --> Fuse[Reciprocal rank fusion]
  Fuse --> Rank[Lexical or ONNX reranker]
  Rank --> Coverage[Check topic coverage and screen passages]
  Coverage --> Model[Extractive provider or model evidence selection]
  Model --> Guard[Verbatim evidence validation]
  Guard --> UI
  Guard --> Metrics[Prometheus and latency logs]
  Golden[Version-pinned golden cases] --> Eval[Evaluation runner]
  Eval --> Policy
  Golden --> Train[Drug-disjoint LoRA training]
  Train --> Registry[Local MLflow registry]
  Registry --> Rank
```

## Source and identity

The bulk script streams `results.item` from an openFDA ZIP. It retains one revision per eligible generic for the demo. The manifest records bulk provenance and SHA-256 per canonical JSON record. Bootstrap can stream a saved partition or retrieve exactly those revision IDs from openFDA's keyless query endpoint. It verifies every digest before publishing the local file. A missing revision fails the build and can be restored from the matching bulk archive. Bootstrap publishes verified data with an atomic rename. The exploratory sampler writes to `.local/fresh-sample.json` and keys its download cache by URL and export date.

PostgreSQL owns label text. The label set ID identifies the product-label series and the revision ID identifies one SPL document. Effective date and version are stored separately. Per-label transactions make concurrent repeated imports safe. All revision rows are retained and search joins to the greatest imported version for each set. OpenSearch is a rebuildable BM25 projection. Reindex after ingestion to publish a fresh alias. A PostgreSQL advisory lock allows one publisher per database and alias. Search resolves returned IDs against current PostgreSQL rows. Older indices remain available for operator cleanup, including a publication whose HTTP response was lost.

Each section is a contiguous span of the openFDA JSON field as published, with multiple field values joined by blank lines. Passages overlap at word boundaries. The answer gate and the citation page both use those source strings, so punctuation and whitespace survive from evidence to display. DailyMed links use the set ID to help readers check the official revision history.

## Retrieval and answer generation

- A signed-hash word vector is the deterministic embedding baseline. pgvector ranks exact cosine distance within the drug scope. The sign comes from an independent hash. Startup migrates old vectors in place in one transaction while preserving passage IDs and source text. Exact search works at the measured scale. A learned embedding and HNSW need a separate recall and latency comparison.
- PostgreSQL full-text search uses English stemming, a stored tsvector and GIN indexing, with length-normalized `ts_rank_cd`. OpenSearch provides native BM25. Reciprocal rank fusion merges ordered lists without assuming comparable scores. The final lexical reranker weighs query overlap, section cues and fused position. The optional ONNX classifier assigns probabilities to section types and combines them with fused position.
- The request policy rejects recognizable requests for individualized advice or instructions that attempt to override the service. It scopes an implicit query to one drug. An explicit drug can disambiguate a query about an interaction. Retrieved passages containing recognized instruction phrases are dropped. Before contacting the provider, English stemming checks that the retrieved passages cover the named subject. That check can cause false refusals on synonyms or unsupported phrasing.
- The deterministic provider ranks excerpts using query overlap. An HTTP provider selects a numbered excerpt. The application constructs the answer and citation from that exact excerpt and validates the structured response. On invalid output it retries once and then refuses. Free-form generation was rejected because finding a source quote does not verify every claim in a paraphrase.
- Exact quotation verifies provenance. It cannot prove a quote answers the question. The golden rubric measures that separately, and the research-only UI exposes the source context. The topic-coverage and injection checks are conservative heuristics. The tests cover the phrases they are designed to catch.

To use OpenSearch in the Docker web app, first run the data setup below, including
`--index-opensearch`. Then run `LABELQA_KEYWORD=opensearch docker compose --profile opensearch up --build -d --wait app`. The manual Compose setup publishes the web UI on loopback port 8000. The README demo script uses an automatically assigned loopback port and a separate project.

## Evaluation and MLOps

The gold file contains supplementary task data, including exact revision IDs, named sections, required phrases, and negative intent classes. Neither labels from the rubric nor expected answers go into model prompts. The fake CI provider does not open the golden file. The runner computes section recall@1 and @5, exact reference phrase presence in the top five, exact citation validity, phrase-based correctness, negative refusal, false refusal and latency. The rubric independently checks that the answer consists of its cited quotes. CI runs the smoke gate, full five-configuration evaluation, and prompt mutation, including on the nightly schedule. It uploads Markdown tables and per-case JSON. Optional blinded review compares human judgments to the rubric. The gate uses deterministic checks.

LoRA uses a pinned public tiny BERT checkpoint. Training examples contain question text with drug names removed and the expected section class from training drugs only. The held-out drugs never contribute gradients. The run records data hash, split, seed, loss, wall time and held-out accuracy in SQLite-backed MLflow. It verifies tokenizer and PyTorch/ONNX parity at multiple sequence lengths, registers the model, and can restore the registered bundle for application serving. Serving loads the exported tokenizer JSON and ONNX graph without the PyTorch or Transformers training packages. Results compare it with lexical ranking and local Ollama. Local Ollama is an answer provider, while the section classifier only reranks evidence.

## Operations and deployment

The FastAPI process logs elapsed time, retrieval timings, model token counts and marginal model charges per request. The metrics endpoint exposes counters and histograms without question or drug labels as dimensions. Question bodies are capped at 8 KiB before parsing. PostgreSQL pool acquisition and statements have separate timeouts. The readiness check verifies a database connection and database outages return HTTP 503. A hosted provider requires an HTTPS endpoint and a key. The fake and Ollama runs incur no metered model charges. Docker service energy and cloud infrastructure costs are separate.

Local Compose uses Postgres and runs OpenSearch only when requested. The validated Terraform configuration targets ARM64 ECS Fargate behind an HTTPS ALB with private RDS, TLS certificate verification to Postgres, and secrets injected by ECS. It uses the database master user for demo bootstrap. Production should create a restricted role after schema initialization. Deployment, load testing and billed runs are documented in [Next steps](NEXT_STEPS.md).

## Reproduce data and evaluation

For the local disposable benchmark and smoke gate, run `./scripts/test.sh`. To keep the sample databases running for experiments:

```sh
uv sync --locked
uv run --locked python -m scripts.bootstrap
docker compose --profile opensearch up -d --wait postgres opensearch
uv run --locked python -m scripts.ingest .local/sample.json --index-opensearch
uv run --locked python -m scripts.evaluate --keyword both --gate
uv run --locked python -m scripts.mutation_demo
```

The default evaluator writes `.local/eval.json` and the corresponding Markdown table. Stop the databases with `docker compose --profile opensearch down`.

To train, register and serve the local LoRA model with the sample ingested:

```sh
uv sync --locked --group ml
uv run --locked --group ml python -m scripts.train --device cpu
uv run --locked --group ml python -m scripts.registered_model --version 1 --output .local/restored-ranker
uv run --locked --group ml python -m scripts.evaluate --split held_out --strategy rerank --onnx-dir .local/restored-ranker
LABELQA_ONNX_DIR=.local/restored-ranker uv run --locked --group ml uvicorn labelqa.web:app --port 8001
```

When the registry already has a model, use the version printed by training. To try a local installed Ollama model, run `LABELQA_PROVIDER=ollama LABELQA_MODEL=lfm3:latest ./scripts/demo.sh`.

## Data and provider configuration

```sh
# Extract a fresh manageable sample from the current bulk partition.
uv run --locked python -m scripts.sample --output .local/fresh-sample.json

# Restore the exact golden corpus from the locally archived bulk file.
uv run --locked python -m scripts.bootstrap --bulk .local/partition.zip

# Ingest another openFDA JSON or ZIP document.
uv run --locked python -m scripts.ingest .local/fresh-sample.json --index-opensearch
```

Keep the evaluation database on the pinned sample. Ingest a fresh sample into a different database and use a separate OpenSearch instance if you want to experiment with broader coverage. The exact partition and checksum are in [the sample manifest](../data/manifest.json).

| Variable | Default | Purpose |
|---|---|---|
| `LABELQA_DATABASE_URL` | local Compose Postgres | PostgreSQL DSN |
| `LABELQA_DATABASE_PASSWORD` | unset | Optional secret overriding the DSN password |
| `LABELQA_BOOTSTRAP` | unset outside Compose | JSON or ZIP ingested when the service starts |
| `LABELQA_STRATEGY` | `rerank` | `vector`, `hybrid`, or `rerank` |
| `LABELQA_KEYWORD` | `postgres` | `postgres` or `opensearch` |
| `LABELQA_OPENSEARCH_URL` | `http://127.0.0.1:59200` | Keyword index endpoint |
| `LABELQA_ONNX_DIR` | unset | Directory containing the exported classifier and tokenizer |
| `LABELQA_PROVIDER` | `fake` | `fake`, `ollama`, or OpenAI-compatible `hosted` |
| `LABELQA_MODEL_URL` | Ollama on port 11434 | Model endpoint base URL |
| `LABELQA_MODEL` | `qwen2.5:1.5b` | Model tag or provider model ID |
| `LABELQA_MODEL_KEY` | unset | Explicitly supplied hosted-provider credential |
| `LABELQA_INPUT_USD_PER_MILLION`, `LABELQA_OUTPUT_USD_PER_MILLION` | 0 | User-supplied provider rates |
