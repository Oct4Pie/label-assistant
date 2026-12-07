# FDA Label Assistant

Ask a question about an FDA drug label and get a verbatim excerpt linked to the exact revision and section. For research and education only.

[![Metformin boxed-warning answer with a citation](docs/media/answer.png)](docs/media/citation.png)

## Quick start

Start Docker with Compose v2.24.4 or newer.

```sh
./scripts/demo.sh
```

Open the printed URL. The first build checks a sample of public labels against pinned digests. You can run it without an API key and stop it with `./scripts/demo.sh down`.

The default setup answered 79 of 96 answerable benchmark questions correctly. A spot check found useful answers to about 4 of 15 pharmacist questions. [Methods and results](docs/RESULTS.md)

[Design and deployment](docs/DESIGN.md) · [MIT](LICENSE) · [HTMX license](labelqa/static/htmx.LICENSE)

I used AI coding tools to build the app. Run `./scripts/test.sh` with Docker and uv to check citations and refusals.
