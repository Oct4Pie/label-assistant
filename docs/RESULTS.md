# Measured results

Measured on December 5, 2026 on an Apple M5 Max with 18 CPU cores and 128 GiB unified memory. Python ran natively on macOS. Postgres 17 with pgvector 0.8.1 and OpenSearch 2.19.2 ran in Docker. The full workload used 12 label revisions, 1,369 passages, 96 answerable questions and 72 refusal cases. Queries ran sequentially against an already loaded corpus. Timings measure service processing and exclude HTTP client round trips to FastAPI, offline grading and model loading.

## Second-pass test results

Measured on December 5, 2026 on the same Apple M5 Max with 18 CPU cores and 128 GiB unified
memory. Python 3.12 and ONNX Runtime ran on the host. Postgres 17 with pgvector 0.8.1 and
OpenSearch 2.19.2 ran in Docker.

| Pytest workload | Before | After |
|---|---:|---:|
| Standard suite, including database and search integration tests | 26 | 51 |
| Separate check on an existing MLflow-restored ONNX artifact | 1 | 1 |
| Total passing tests across both workloads | 27 | 52 |

The standard suite now includes a generated CPU ONNX model. The separate restored-artifact
check used an existing local bundle for both measurements. Coverage.py reported 573 of 593
statements (96.6%) and 100 of 114 branches (87.7%) in `labelqa/` during the 51-test run.
Baseline coverage was not measured. The pytest counts and coverage exclude the CLI evaluation
and prompt mutation.

`./scripts/test.sh` also ran the 168-case golden workload across five retrieval configurations,
using 12 label revisions and 1,369 passages. The default Postgres reranker passed with 82 of 96
correct answers, 72 of 72 clean refusals, and zero invalid citations. The deliberate prompt
regression failed the expected gates. See [Tests](REVIEW_GUIDE.md#tests) for the workload and
remaining gaps.

## Retrieval and answers on the full set

| Run | Recall@1 | Recall@5 | Evidence@5 | Correct | Refused negatives | False refusals | Invalid citations | p50 / p95 ms | Model $/question |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| postgres/vector/fake | 62.5% | 97.9% | 93.8% | 71/96 | 72/72 | 6/96 | 0/90 | 8.24 / 13.10 | 0.00000000 |
| postgres/hybrid/fake | 83.3% | 100.0% | 100.0% | 81/96 | 72/72 | 0/96 | 0/96 | 11.39 / 13.59 | 0.00000000 |
| postgres/rerank/fake | 88.5% | 100.0% | 100.0% | 82/96 | 72/72 | 0/96 | 0/96 | 11.89 / 14.10 | 0.00000000 |
| opensearch/hybrid/fake | 82.3% | 99.0% | 99.0% | 82/96 | 72/72 | 1/96 | 0/95 | 21.31 / 25.65 | 0.00000000 |
| opensearch/rerank/fake | 88.5% | 100.0% | 100.0% | 82/96 | 72/72 | 0/96 | 0/96 | 24.57 / 38.34 | 0.00000000 |

Section recall counts the expected label revision and section in the top results. Evidence@5 also requires the expected phrase in a candidate passage. Correctness requires a quote with the expected section and phrase. The citation check verifies exact text in the revision and section resolved through PostgreSQL.

For `amoxicillin-07`, vector-only missed the packaging section in its top five and refused. The PostgreSQL keyword stage found the wording about imprint A45 in its top five. Hybrid retrieved it and answered, then the lexical reranker moved the correct section to first. Signed-hash vectors and stemmed full-text search produce different rankings for terms such as “imprint” and “imprinted.”

The default Postgres reranker returned 96 sourced answers and 72 refusals. It produced zero unverifiable citations and zero false refusals on this sample. Fourteen of its answers fell short of the expected section or phrase. In `bupropion-07`, retrieval found the overdosage section and its required phrase, but the extractor selected a separate sentence about seizure reports that omitted the requested fraction. In `gabapentin-08`, the quote did give the imprint, but came from Dosage Forms and Strengths instead of the gold How Supplied section. The strict section rubric marked it wrong.

### Stage latency and keyword backend

| Backend with lexical rerank | Keyword Recall@1 | Keyword Recall@5 | Vector p50 ms | Keyword p50 ms | RRF p50 ms | Rerank p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| PostgreSQL | 74.0% | 96.9% | 3.78 | 3.57 | 0.03 | 0.63 |
| OpenSearch | 84.4% | 100.0% | 4.57 | 14.69 | 0.03 | 0.65 |

OpenSearch found more relevant first-stage sections. Both paths reached 82 correct answers after reranking, so on this corpus the extra service bought better first-stage recall without improving end-to-end correctness. The published OpenSearch primary used 891,613 index bytes. Postgres used 8,511,488 bytes total for labels, sections, chunks and their indices, including vector storage. Those figures measure different storage scopes. A post-run Docker snapshot showed 47.74 MiB for Postgres and 1.036 GiB for OpenSearch. The OpenSearch container had a 512 MiB JVM heap configuration and also held test indices. The keyword timing includes the HTTP call and a PostgreSQL lookup to resolve returned IDs. Both used local containers with zero service charges.

## Held-out model comparison

The split used clopidogrel, ibuprofen, metformin and montelukast with 32 answerable and 24 refusal cases. The ONNX row uses the registered model restored through MLflow. The Ollama row uses the lexical reranker and the installed `lfm3:latest` model for excerpt selection.

| Run | Recall@1 | Recall@5 | Evidence@5 | Correct | Refused negatives | False refusals | Invalid citations | p50 / p95 ms | Model $/question |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| postgres/rerank/fake | 87.5% | 100.0% | 100.0% | 27/32 | 24/24 | 0/32 | 0/32 | 16.84 / 24.16 | 0.00000000 |
| postgres/rerank/fake/onnx | 90.6% | 100.0% | 100.0% | 29/32 | 24/24 | 0/32 | 0/32 | 16.84 / 19.49 | 0.00000000 |
| postgres/rerank/ollama | 87.5% | 100.0% | 100.0% | 23/32 | 24/24 | 0/32 | 0/32 | 276.49 / 536.00 | 0.00000000 |

LoRA trained on 64 positives for 10 epochs using four CPU threads. The training loop took 0.717 seconds, excluding weight retrieval, setup, export, and registration. The classifier predicted the exact section for 15 of 32 held-out questions before fusion with the existing ranking. The full pipeline with its fused-position prior answered 29 of 32 correctly. MLflow run `5774188bee1943d888c17f8dd058d3e9` registered version 1. The run checked PyTorch/ONNX logit parity and the registered bundle subsequently ran in ONNX Runtime.

On `ibuprofen-05`, Ollama returned the sentence about when risk may occur. The ONNX-plus-fake stack selected introductory boxed-warning text that omitted timing. ONNX also moved the expected section out of first place on `ibuprofen-08` and `metformin-04`, though both still answered correctly. Its aggregate improvement is on this split and workload. Ollama reported 51,678 input tokens and 259 output tokens across all 56 cases including any retries, with a 271.87 ms median provider time among calls that reached it. All local rows used zero metered model dollars per question. The source of the remaining deployment, hosted-model and rented-GPU work is [Next steps](NEXT_STEPS.md).

## CI prompt mutation and qualitative checks

The 36-case smoke run gave the default configuration 10/12 correct answers, 24/24 refusal cases, and zero invalid citations. Raising the prompt's minimum overlap from 2 to 99 preserved retrieval and cut correct answers to 0/12, with 12/12 false refusals. The runner exited 1 on both the 75% correctness floor and the 10% false-refusal ceiling. `scripts.mutation_demo` asserts the failing exit locally and in the workflow.

An author spot check compared the amoxicillin packaging recovery, bupropion fraction miss, gabapentin duplicate section and ibuprofen timing comparison to the source text. It is a qualitative check by the AI coding agent. The blinded review script measures owner or reviewer agreement separately. The safety tests also indexed an instruction-bearing label passage and verified that the assistant refused when that was the only apparent evidence.

## Reproduce

```sh
uv run --locked python -m scripts.evaluate --keyword both --gate --output .local/full.json
uv run --locked python -m scripts.evaluate --split smoke --keyword both --gate --output .local/smoke.json
uv run --locked python -m scripts.mutation_demo
uv run --locked --group ml python -m scripts.evaluate --split held_out --strategy rerank \
  --onnx-dir .local/restored-ranker --output .local/held-onnx.json
LABELQA_MODEL=lfm3:latest uv run --locked python -m scripts.evaluate --split held_out \
  --strategy rerank --provider ollama --output .local/held-ollama.json
```
