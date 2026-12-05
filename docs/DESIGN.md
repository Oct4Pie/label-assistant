# Design

Readers need to find what an FDA label actually says and trace the answer to the exact section and label revision. This is a research and education tool. It does not recommend treatment or calculate a dose.

```mermaid
flowchart LR
  FDA[openFDA bulk partition] --> Parse[Parse and chunk versioned sections]
  Parse --> PG[(Postgres and pgvector)]
  PG --> OS[(Optional OpenSearch projection)]
  UI[Web UI or API] --> Policy[Question policy and drug scope]
  Policy --> Search[Vector and keyword retrieval]
  PG --> Search
  OS --> Search
  Search --> Fuse[Reciprocal rank fusion]
  Fuse --> Rank[Lexical or ONNX reranker]
  Rank --> Model[Answer provider]
  Model --> Guard[Exact quote and evidence checks]
  Guard --> UI
  Guard --> Metrics[Prometheus and latency logs]
  Golden[Versioned golden cases] --> Eval[Evaluation runner]
  Eval --> Search
  Eval --> Guard
  Golden --> Train[Drug-disjoint LoRA training]
  Train --> Registry[Local MLflow registry]
  Registry --> Rank
```

## Decisions

- PostgreSQL owns the label text. A label revision is immutable once imported and each set exposes its latest imported revision to search. Historical revisions remain available for resolving citations. OpenSearch is a rebuildable keyword index and candidates are resolved against current PostgreSQL rows.
- Index separately by section and chunk. Preserve source whitespace for exact quotation and show section text at an internal, revision-specific evidence URL. The DailyMed set link provides a second route to the publisher.
- The default vector model uses deterministic feature hashing and can run in CI without downloaded weights. Keyword ranking includes coverage and length normalization with PostgreSQL full-text matching. OpenSearch provides native BM25. Reciprocal rank fusion avoids comparing incompatible raw scores. Measure candidate recall separately from the quality of answers.
- Return only source excerpts as successful answers. Validate that quotes are complete candidate passages and belong to the cited hit. This makes the evidence check stricter and simplifies review. Optional local generation selects evidence through the same gate. Free-form summaries were rejected because exact quotes alone cannot verify new claims in a paraphrase.
- Scope queries to one known drug and apply conservative policy for individualized advice. Labels are untrusted data. Prompt-like passages are excluded from the answer stage. This is a narrow safeguard with adversarial fixtures, not a general-purpose prompt-injection classifier.
- Freeze a small bulk sample and use ID-level expected evidence and human-reviewed source phrases for evaluation. Keep rubrics outside the provider prompt and hold out groups by drug for training. CI exercises the actual HTTP and storage paths with the fake provider. Local hosted-provider and hosted-infrastructure measurements require separate authorization.
