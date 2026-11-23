# Evaluation results

_Generated 2026-11-23 08:52, 20 labelled KPI values._

## Retrieval (20 labelled KPI values)

A passage is relevant if it covers the labelled page and contains the labelled number. `extractor_context` = the passages actually sent to the LLM (hit@10 column = found anywhere in that context).

| source | method | n | hit@1 | hit@3 | hit@5 | hit@10 | mrr@10 | sec_per_query |
|---|---|---|---|---|---|---|---|---|
| docling | hybrid · no rows | 20 | 0.05 | 0.30 | 0.50 | 0.75 | 0.25 | 0.10 |
| docling | dense | 20 | 0.10 | 0.45 | 0.50 | 0.75 | 0.32 | 0.05 |
| docling | bm25 | 20 | 0.20 | 0.55 | 0.70 | 0.75 | 0.40 | 0.06 |
| docling | hybrid | 20 | 0.35 | 0.65 | 0.75 | 0.75 | 0.49 | 0.10 |
| docling | hybrid + prior | 20 | 0.40 | 0.60 | 0.75 | 0.75 | 0.52 | 0.10 |
| docling | hybrid + rerank minilm | 20 | 0.45 | 0.75 | 0.80 | 0.80 | 0.59 | 3.07 |
| docling | hybrid + prior + rerank minilm | 20 | 0.50 | 0.65 | 0.80 | 0.80 | 0.60 | 2.69 |
| docling | hybrid + rerank bge | 20 | 0.50 | 0.85 | 0.85 | 0.85 | 0.65 | 19.75 |
| docling | hybrid + rerank bge + prior | 20 | 0.55 | 0.80 | 0.85 | 0.85 | 0.66 | 45.97 |
| docling | extractor context · baseline | 20 | – | – | – | 0.85 | – | 0.59 |
| docling | extractor context · default | 20 | – | – | – | 1.00 | – | 0.57 |
| pymupdf_baseline | hybrid | 20 | 0.15 | 0.30 | 0.60 | 0.75 | 0.31 | 0.06 |
| pymupdf_baseline | dense | 20 | 0.10 | 0.40 | 0.60 | 0.70 | 0.29 | 0.04 |
| pymupdf_baseline | bm25 | 20 | 0.10 | 0.30 | 0.50 | 0.75 | 0.28 | 0.01 |
| pymupdf_baseline | hybrid + prior + rerank minilm | 20 | 0.10 | 0.35 | 0.50 | 0.70 | 0.27 | 5.42 |
