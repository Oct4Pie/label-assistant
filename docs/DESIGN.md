# Design

```mermaid
flowchart LR
  FDA[openFDA JSON or ZIP] --> PG[(Versioned labels in PostgreSQL)]
  PG --> OS[(Optional OpenSearch index)]
  Q[HTMX or API question] --> P[Advice, instruction and drug checks]
  P --> R[Vector and keyword retrieval]
  PG --> R
  OS --> R
  R --> F[Rank fusion and reranking]
  F --> S[Subject check and excerpt selection]
  S --> V[Validate quotes]
  V --> A[Answer with revision and section links]
```

## Decisions

- Keep each revision in PostgreSQL so newer imports can't break old citations. Import each revision in one transaction. Search uses the highest version per set. Overlapping passages preserve source text.
- Bundle the compressed benchmark snapshot so tests and demo builds can restore the same labels without calling openFDA. Bootstrap verifies each revision against the pinned digests. Data provided by the U.S. Food and Drug Administration. [Manifest](../data/manifest.json) · [openFDA dataset](https://open.fda.gov/data/spl/)
- Use exact cosine over signed hashed bag-of-words vectors. At this scale, a learned model or HNSW adds complexity without a measured gain.
- Fuse ranks because cosine and keyword scores use different scales. PostgreSQL uses stemming, GIN and length-normalized ranking. OpenSearch adds BM25. Reindex after ingestion and verify the alias before pruning old indices. A database lock serializes publication. Results resolve against current PostgreSQL rows.
- Select numbered excerpts because a quote can't verify a paraphrase. The offline selector scores word overlap. Invalid model output gets one retry before refusal. Exact quotes can miss the question.
- Search one drug so an ambiguous query can't pick the source label. For interactions, API field `drug` selects the label. Advice, instruction and subject checks can miss unfamiliar phrasing or reject valid synonyms. The demo lacks formulation selection. Tables become plain text.
- Split LoRA training by drug because random question splits can leak drug-specific patterns. Strip drug names and log the split and seed in MLflow. Check tokenizer and logit parity against ONNX. Serving loads the graph and tokenizer directly. Rubric phrases stay out of prompts.

## Local evaluation

```sh
uv sync --locked
uv run --locked python -m scripts.bootstrap
docker compose --profile opensearch up -d --wait postgres opensearch
uv run --locked python -m scripts.ingest .local/sample.json --index-opensearch
uv run --locked python -m scripts.evaluate --keyword both --gate
uv run --locked python -m scripts.mutation_demo
```

Reports go to `.local/eval.json` and `.local/eval.md`. You can also restore the pinned sample with `uv run --locked python -m scripts.bootstrap --bulk /path/to/partition.zip` using the original partition listed in the manifest. Run `uv run --locked python -m scripts.sample` for new labels and ingest the output into a separate database and index.

To try the OpenSearch web app, run `LABELQA_KEYWORD=opensearch docker compose --profile opensearch up --build -d --wait app` after indexing. It listens on loopback port 8000. Stop the project with `docker compose --profile opensearch down`.

```sh
uv sync --locked --group ml
uv run --locked --group ml python -m scripts.train --device cpu
uv run --locked --group ml python -m scripts.registered_model --version 1 --output .local/restored-ranker
uv run --locked --group ml python -m scripts.evaluate --split held_out --strategy rerank --onnx-dir .local/restored-ranker
LABELQA_ONNX_DIR=.local/restored-ranker uv run --locked --group ml uvicorn labelqa.web:app --port 8001
```

Use the version printed by training. To try Ollama, run `LABELQA_PROVIDER=ollama LABELQA_MODEL=lfm3:latest ./scripts/demo.sh`. Provider options and defaults live in [settings](../labelqa/config.py).

## AWS deployment

Terraform targets ARM64 ECS Fargate, an HTTPS load balancer and private RDS with TLS verification. Use an existing ECR repository, VPC, two public subnets, two private DB subnets and an ACM certificate. Run these commands from the repo root after signing in to AWS.

```sh
export AWS_REGION=us-west-2
export LABELQA_ECR_REPOSITORY=label-assistant
export LABELQA_ECR_URI=ACCOUNT.dkr.ecr.us-west-2.amazonaws.com/label-assistant
aws ecr get-login-password --region "$AWS_REGION" |
  docker login --username AWS --password-stdin "${LABELQA_ECR_URI%%/*}"
docker buildx build --platform linux/arm64 -t "$LABELQA_ECR_URI:demo" --push .
LABELQA_IMAGE_DIGEST="$(aws ecr describe-images --repository-name "$LABELQA_ECR_REPOSITORY" \
  --image-ids imageTag=demo --query 'imageDetails[0].imageDigest' --output text)"
export TF_VAR_region="$AWS_REGION" TF_VAR_image="$LABELQA_ECR_URI@$LABELQA_IMAGE_DIGEST"
export TF_VAR_vpc_id=vpc-REPLACE
export TF_VAR_public_subnet_ids='["subnet-PUBLIC_A","subnet-PUBLIC_B"]'
export TF_VAR_database_subnet_ids='["subnet-PRIVATE_A","subnet-PRIVATE_B"]'
export TF_VAR_certificate_arn=arn:aws:acm:us-west-2:ACCOUNT:certificate/REPLACE
terraform -chdir=infra init
terraform -chdir=infra plan -out=demo.tfplan
terraform -chdir=infra apply demo.tfplan
terraform -chdir=infra output -raw load_balancer_dns
```

Point the certificate hostname at the load balancer and test TLS, health, questions and citations. ECS injects the database secret. The template uses the master role for bootstrap. Set up a restricted serving role and review backups, rotation, access, and rate limits before opening access.

Question bodies are capped at 8 KiB. Pool checkout and statements have separate timeouts. Database outages return 503. Logs and Prometheus track stage timing, tokens and estimated charges. Metric labels omit question text and drug names.

To measure a hosted provider, set `LABELQA_MODEL_URL` to its HTTPS API, `LABELQA_MODEL` to the model ID, and supply `LABELQA_MODEL_KEY` through the environment. Set `LABELQA_INPUT_USD_PER_MILLION` and `LABELQA_OUTPUT_USD_PER_MILLION` to the provider rates. Use the synthetic held-out questions since requests send question text and public excerpts to the provider.

```sh
uv run --locked python -m scripts.evaluate --split held_out --strategy rerank \
  --provider hosted --output .local/hosted.json
```
