# Next steps

## Hosted demo and paid model

Deployment, hosted inference, and cloud infrastructure cost are **not yet measured**. The checked-in infrastructure was validated locally. No deployed demo link exists. The following commands are for an owner-authorized deployment in an AWS account with an existing ECR repository, VPC, two public subnets, two private DB subnets, and an issued ACM certificate. Use a new, explicitly provided AWS login.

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

Point the certificate hostname to the printed ALB name. Use your domain's existing DNS and confirm the TLS, health, question and citation routes before adding a demo link. Check secret rotation, database bootstrapping permissions, backups and access controls before leaving the demo public. ALB, ECS, RDS, logs and registry charges need review in the AWS billing console.

A hosted model comparison is **not yet measured**. Use a new, authorized credential and explicitly set the actual model rates before running. Run against the same held-out questions and compare both the answer stack and the stage metrics. Use the provider's own billing record where available.

```sh
export LABELQA_MODEL_URL=https://PROVIDER/v1
export LABELQA_MODEL=MODEL_ID
read -rs LABELQA_MODEL_KEY
export LABELQA_MODEL_KEY
export LABELQA_INPUT_USD_PER_MILLION=REPLACE_WITH_RATE
export LABELQA_OUTPUT_USD_PER_MILLION=REPLACE_WITH_RATE
uv run --locked python -m scripts.evaluate --split held_out --strategy rerank \
  --provider hosted --output .local/hosted.json
unset LABELQA_MODEL_KEY
```

The hosted provider receives the prompt and public label excerpts. Use the synthetic research questions from the harness for this comparison.

## Rented GPU

Rented GPU training time, cost, and performance are **not yet measured**. The CPU run exercises training, export, registry, and inference end to end. On an explicitly approved NVIDIA Linux host with a compatible CUDA 12.8 driver, run:

```sh
uv sync --locked --group ml
uv pip install --reinstall torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
/usr/bin/time -v uv run --no-sync python -m scripts.train --device cuda \
  --output .local/gpu/ranker
uv run --no-sync python -m scripts.registered_model --database .local/gpu/mlflow.db \
  --version 1 --output .local/gpu/restored
```

Record instance startup and stop timestamps, GPU name, the invoice or charged instance interval and rate, CUDA/Torch versions, and the MLflow run output. Keep net training time and billed wall time separate. Evaluate `.local/gpu/restored` on the same held-out split and shut down the rented instance.

## Owner review, scale and release

Independent human/rubric agreement and concurrent-load throughput are **not yet measured**. Generate the blind sheet, review the exact label sections, enter binary judgments, then compute agreement. Reserve a fresh set of drugs and queries for a release evaluation.

```sh
uv run --locked python -m scripts.evaluate --strategy rerank --output .local/review-run.json
uv run --locked python -m scripts.review --report .local/review-run.json --sheet .local/human.csv
# Review the sources and fill human_correct with 0 or 1.
uv run --locked python -m scripts.review --report .local/review-run.json --sheet .local/human.csv --score

```

For a throughput baseline, use the Go `hey` CLI against the local Docker app. Keep concurrency, warm-up, label count and machine details with the measurements.

```sh
mkdir -p .local/bin
GOBIN="$PWD/.local/bin" go install github.com/rakyll/hey@v0.1.4
.local/bin/hey -z 30s -c 20 -m POST -T application/json \
  -d '{"question":"What lactic acidosis outcome involving resistant bradyarrhythmias is in the metformin boxed warning?"}' \
  http://127.0.0.1:8000/api/ask
```

When a PR demonstration is authorized, show a failing run with `minimum_overlap=99` in `labelqa/answer_prompt.txt`, then restore the prompt and show the passing run. The local mutation script already checks both paths without modifying the tracked prompt.

If openFDA no longer returns one of the pinned revisions, run `uv run --locked python -m scripts.bootstrap --bulk /path/to/the/archived-partition.zip`. For repeatable hosted CI across data updates, give the runner read access to an owner-approved archive of that public bulk file. A versioned DailyMed SPL fallback would also need a reviewed text conversion and corpus parity test.
