# Results

Dec 5, 2026 · Apple M5 Max, 18 CPU cores, 128 GiB · Python 3.12 on macOS · PostgreSQL 17/pgvector 0.8.1 and OpenSearch 2.19.2 in Colima · 12 revisions, 1,369 passages, 96 answerable questions and 72 negatives, run sequentially.

The default answered 79 of 96 (82%) answerable benchmark questions written alongside the system. A separate spot check found useful answers for about 4 of 15 (27%) natural pharmacist questions. Independent grading and larger-corpus results remain open.

## Full benchmark

| Run | Recall@1 | Recall@5 | Evidence@5 | Correct | Refused negatives | False refusals | Invalid citations | p50 / p95 ms | Model $/question |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| postgres/vector/fake | 74.0% | 97.9% | 91.7% | 72/96 | 72/72 | 4/96 | 0/92 | 10.87 / 90.53 | 0.00000000 |
| postgres/hybrid/fake | 82.3% | 99.0% | 96.9% | 76/96 | 72/72 | 1/96 | 0/95 | 12.06 / 75.62 | 0.00000000 |
| postgres/rerank/fake | 89.6% | 100.0% | 100.0% | 79/96 | 72/72 | 0/96 | 0/96 | 10.45 / 27.32 | 0.00000000 |
| opensearch/hybrid/fake | 80.2% | 100.0% | 97.9% | 76/96 | 72/72 | 0/96 | 0/96 | 21.70 / 34.77 | 0.00000000 |
| opensearch/rerank/fake | 87.5% | 100.0% | 100.0% | 78/96 | 72/72 | 0/96 | 0/96 | 25.41 / 68.56 | 0.00000000 |

Recall checks revision and section. Evidence@5 adds the reference phrase. Correct answers quote it verbatim from the expected section. Latency excludes grading, model loading and FastAPI round trips. Other jobs shared the machine.

Keyword search recovered `lisinopril-07` after the vector top five missed. The quote for `bupropion-07` omitted the requested fraction. For `gabapentin-08`, the rubric rejected the section despite the right imprint.

Independent sign hashing raised vector recall@1 from 62.5% to 74.0%. Default reranked recall@1 rose from 88.5% to 89.6%, while correct answers fell from 82 to 79.

## Keyword stages

| Backend with lexical rerank | Keyword Recall@1 | Keyword Recall@5 | Vector p50 ms | Keyword p50 ms | RRF p50 ms | Rerank p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| PostgreSQL | 74.0% | 96.9% | 3.14 | 3.68 | 0.02 | 0.61 |
| OpenSearch | 84.4% | 100.0% | 3.96 | 16.70 | 0.03 | 0.69 |

OpenSearch used 891,501 bytes (primary index) and 991.3 MiB RAM (512 MiB JVM heap). PostgreSQL used 7,839,744 bytes (three tables and indexes, including vectors) and 34.62 MiB RAM. The disk figures cover different data. Local service charges were zero. Power and cloud costs went unmeasured.

## Held-out models

Clopidogrel, ibuprofen, metformin and montelukast. 32 answerable questions and 24 negatives.

| Run | Recall@1 | Recall@5 | Evidence@5 | Correct | Refused negatives | False refusals | Invalid citations | p50 / p95 ms | Model $/question |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| postgres/rerank/fake | 90.6% | 100.0% | 100.0% | 27/32 | 24/24 | 0/32 | 0/32 | 26.85 / 60.92 | 0.00000000 |
| postgres/rerank/fake/onnx | 84.4% | 100.0% | 100.0% | 28/32 | 24/24 | 0/32 | 0/32 | 18.83 / 40.41 | 0.00000000 |
| postgres/rerank/ollama | 90.6% | 100.0% | 100.0% | 23/32 | 24/24 | 0/32 | 0/32 | 274.55 / 616.86 | 0.00000000 |

PyTorch 2.15.0 trained LoRA on 64 examples for 10 epochs on four CPU threads. The loop took 1.18 seconds including loss logging, excluding setup, download, export and registration. The classifier predicted 15/32 section types correctly. MLflow run `92f2a5fb8fd64857815a520be70b8af6` registered version 2, which passed a separate restore and inference test.

Ollama (`lfm3:latest`) quoted the timing detail for `ibuprofen-05`. ONNX with the offline selector quoted the introductory warning. Ollama reported 51,441 input and 259 output tokens across 56 questions including retries. Median provider time was 224.89 ms when called. Hosted quality, billed cost and rented GPU results remain unmeasured.

## Checks

The clean-clone suite passed 73 tests in 11.85 seconds with 95% combined statement and branch coverage. The separate restored-model test brought the count to 74. Playwright checked a highlighted citation and a personal dosing refusal.

The smoke gate had 10/12 correct and 24/24 clean refusals. Changing the overlap threshold from 2 to 99 gave 0/12 correct, 12/12 false refusals and exit 1. Retrieval scores held. Run `./scripts/test.sh`. CI attaches reports and runs the gate nightly.

Terraform passed format, lockfile initialization, validation and lint checks locally. AWS behavior, public deployment, failover and concurrent throughput still need measurement.
