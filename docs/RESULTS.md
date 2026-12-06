# Measured results

Measured on December 5, 2026 on an Apple M5 Max with 18 CPU cores and 128 GiB unified memory. Python 3.12 ran on macOS. PostgreSQL 17 with pgvector 0.8.1 and OpenSearch 2.19.2 ran in Colima Docker containers. The full workload used 12 label revisions, 1,369 passages, 96 answerable questions and 72 negative cases. Questions ran sequentially against the loaded corpus. Timings cover service processing and exclude offline grading, model loading and HTTP round trips to FastAPI. Other projects were active on the machine, so treat latency figures as a local baseline.

## Third-pass verification

The fresh clone passed **73 pytest tests** in 11.85 seconds. Coverage.py reported 95% combined statement and branch coverage for `labelqa/`. A separate test of the freshly trained, registry-restored bundle passed, for **74 passing tests** across both workloads. Pytest counts exclude golden runs and the prompt mutation.

The clean clone ran the README demo and test commands with no `LABELQA_*` settings or preexisting checkout artifacts. Docker used its ordinary image and build cache. The default Colima host socket stopped responding mid-session, so the rerun used a temporary local socket to reach the same VM. The demo verified a boxed-warning API citation before the suite ran. A separate Playwright run captured the live [answer](media/answer.png) and its [highlighted source](media/citation.png) and checked a dosing refusal.

## Retrieval and answers on the full set

| Run | Recall@1 | Recall@5 | Evidence@5 | Correct | Refused negatives | False refusals | Invalid citations | p50 / p95 ms | Model $/question |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| postgres/vector/fake | 74.0% | 97.9% | 91.7% | 72/96 | 72/72 | 4/96 | 0/92 | 10.87 / 90.53 | 0.00000000 |
| postgres/hybrid/fake | 82.3% | 99.0% | 96.9% | 76/96 | 72/72 | 1/96 | 0/95 | 12.06 / 75.62 | 0.00000000 |
| postgres/rerank/fake | 89.6% | 100.0% | 100.0% | 79/96 | 72/72 | 0/96 | 0/96 | 10.45 / 27.32 | 0.00000000 |
| opensearch/hybrid/fake | 80.2% | 100.0% | 97.9% | 76/96 | 72/72 | 0/96 | 0/96 | 21.70 / 34.77 | 0.00000000 |
| opensearch/rerank/fake | 87.5% | 100.0% | 100.0% | 78/96 | 72/72 | 0/96 | 0/96 | 25.41 / 68.56 | 0.00000000 |

Recall counts the expected revision and section. Evidence@5 also requires the expected phrase in a retrieved passage. Correctness requires the answer to consist of its quotes and include the expected section and phrase. The citation check verifies the quote verbatim against PostgreSQL.

For `lisinopril-07`, vector-only missed the Overdosage section in its top five and refused. Postgres full-text search found the expected passage in first place, and RRF kept it first. Both hybrid configurations using Postgres answered correctly.

Fixing the embedding hash sign improved vector-only recall@1 from 62.5% in the second pass to 74.0% in the third. It also changed the candidates available to the other ranks. Default reranked recall@1 rose from 88.5% to 89.6%, while correct answers fell from 82 to 79 out of 96. The reranker still beat vector-only by seven answers. The default returned 96 quotes and refused all 72 negatives, with zero false refusals and zero invalid citations.

In `bupropion-07`, the top five contained the required overdose evidence, but the selected sentence omitted the fraction the question asked for. In `gabapentin-08`, the quote contained the imprint and came from Dosage Forms and Strengths. The rubric expected How Supplied, so it marked the answer incorrect.

### Stage latency and keyword backend

| Backend with lexical rerank | Keyword Recall@1 | Keyword Recall@5 | Vector p50 ms | Keyword p50 ms | RRF p50 ms | Rerank p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| PostgreSQL | 74.0% | 96.9% | 3.14 | 3.68 | 0.02 | 0.61 |
| OpenSearch | 84.4% | 100.0% | 3.96 | 16.70 | 0.03 | 0.69 |

OpenSearch had better first-stage section recall. After fusion and reranking it gave 78 correct answers against Postgres's 79, and its keyword stage took longer. OpenSearch used 891,501 bytes for its primary index and 991.3 MiB of container memory in a post-run snapshot with a 512 MiB JVM heap. Postgres used 7,839,744 bytes for the three label tables and their indexes, including vector storage, and 34.62 MiB of container memory. The disk measurements cover different data structures. Both services ran locally with zero service charges.

## Held-out model comparison

The split used clopidogrel, ibuprofen, metformin and montelukast with 32 answerable and 24 refusal cases. The ONNX row uses the registered model restored through MLflow. The Ollama row uses lexical reranking and `lfm3:latest` for excerpt selection.

| Run | Recall@1 | Recall@5 | Evidence@5 | Correct | Refused negatives | False refusals | Invalid citations | p50 / p95 ms | Model $/question |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| postgres/rerank/fake | 90.6% | 100.0% | 100.0% | 27/32 | 24/24 | 0/32 | 0/32 | 26.85 / 60.92 | 0.00000000 |
| postgres/rerank/fake/onnx | 84.4% | 100.0% | 100.0% | 28/32 | 24/24 | 0/32 | 0/32 | 18.83 / 40.41 | 0.00000000 |
| postgres/rerank/ollama | 90.6% | 100.0% | 100.0% | 23/32 | 24/24 | 0/32 | 0/32 | 274.55 / 616.86 | 0.00000000 |

PyTorch 2.15.0 trained LoRA on 64 positive examples for 10 epochs on four CPU threads. The training loop took 1.18 seconds including epoch loss logging. Weight download, setup, export and registration took place outside that timer. The classifier predicted 15 of 32 held-out section types correctly before reranking. Training checked the exported tokenizer and PyTorch/ONNX logit parity for multiple sequence lengths. MLflow run `92f2a5fb8fd64857815a520be70b8af6` registered version 2, which the separate inference test restored and loaded.

ONNX answered one more question correctly than the lexical baseline on this split, while top-one section recall fell from 90.6% to 84.4%. On `ibuprofen-05`, Ollama selected the sentence about when the risk can occur, and ONNX plus the extractor returned the introductory warning without that timing. Ollama reported 51,441 input tokens and 259 output tokens across 56 cases, including any retries. Its median provider time for requests that reached the model was 224.89 ms. Every local stack incurred zero metered model charges. Hosted pricing and performance still need a billed comparison. [Next steps](NEXT_STEPS.md#hosted-demo-and-paid-model)

## CI prompt mutation and qualitative checks

The 36-case smoke run produced 10 of 12 correct answers and 24 of 24 clean refusals. Changing the overlap threshold from 2 to 99 in a temporary prompt left retrieval scores intact and reduced correct answers to zero, with 12 of 12 false refusals. The gate exited 1 on the correctness floor and false-refusal ceiling. The workflow runs the same check.

An AI coding agent spot-checked the lisinopril keyword recovery, bupropion fraction miss, gabapentin duplicate section and ibuprofen timing against source passages. Independent human agreement remains open. [Blinded review commands](NEXT_STEPS.md#owner-review-scale-and-release)

## Reproduce

Use the [Design data setup](DESIGN.md#reproduce-data-and-evaluation) to prepare a persistent evaluation database, or run `./scripts/test.sh` for a disposable full and smoke run.

```sh
uv run --locked python -m scripts.evaluate --keyword both --gate --output .local/full.json
uv run --locked python -m scripts.evaluate --split smoke --strategy rerank --gate --output .local/smoke.json
uv run --locked python -m scripts.mutation_demo
uv run --locked --group ml python -m scripts.evaluate --split held_out --strategy rerank \
  --onnx-dir .local/restored-ranker --output .local/held-onnx.json
LABELQA_MODEL=lfm3:latest uv run --locked python -m scripts.evaluate --split held_out \
  --strategy rerank --provider ollama --output .local/held-ollama.json
```
