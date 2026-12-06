# FDA Label Assistant

Ask a question about an FDA drug label and get a verbatim excerpt linked to the exact revision and section. For research and education only.

[openFDA](https://open.fda.gov/apis/drug/label/) makes label text searchable, but drug names alone don't tell you which revision a quote came from. The citation opens the highlighted passage in context, with a link to the label's revision history on [DailyMed](https://dailymed.nlm.nih.gov/dailymed/).

[![Metformin boxed-warning answer with a citation](docs/media/answer.png)](docs/media/citation.png)

## Quick start

With Docker and Compose v2.24.4 or newer:

```sh
./scripts/demo.sh
```

Open the loopback URL it prints. The first build checks a sample of public labels against pinned digests. The demo runs without an API key. Stop it with `./scripts/demo.sh down`.

With Docker and [uv](https://docs.astral.sh/uv/), run `./scripts/test.sh`. It starts disposable PostgreSQL and OpenSearch containers and runs pytest, the benchmark, and a prompt regression check.

## Results

The default setup answered 79 of 96 (82%) answerable benchmark questions written alongside the system. In a separate spot check, its answers were useful for about 4 of 15 (27%) natural pharmacist questions.

On the benchmark, PostgreSQL keyword search and reranking improved on hashed word vectors alone (79 vs. 72 correct). OpenSearch returned 78 correct and took longer. The default run refused all 72 negative cases and every returned citation matched the source text. [Methods and results](docs/RESULTS.md)

## How it was built

FastAPI and HTMX serve excerpts from versioned labels in PostgreSQL. Retrieval combines exact cosine search over signed hashed bag-of-words vectors with stemmed keyword search. The default selector runs offline, and the app checks each quote against the retrieved passages before returning it. [Design and deployment](docs/DESIGN.md)

## License

The project has no declared license. [Vendored HTMX license](labelqa/static/htmx.LICENSE)
