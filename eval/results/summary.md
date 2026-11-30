# Evaluation results

_Generated 2026-11-30 21:21, 84 labelled KPI values._

## Retrieval (84 labelled KPI values)

A passage is relevant if it covers the labelled page and contains the labelled number. `extractor_context` = the passages actually sent to the LLM (hit@10 column = found anywhere in that context).

| source | method | n | hit@1 | hit@3 | hit@5 | hit@10 | mrr@10 | sec_per_query |
|---|---|---|---|---|---|---|---|---|
| docling | hybrid · no rows | 84 | 0.18 | 0.45 | 0.56 | 0.79 | 0.36 | 0.06 |
| docling | dense | 84 | 0.26 | 0.57 | 0.65 | 0.82 | 0.44 | 0.03 |
| docling | bm25 | 84 | 0.29 | 0.57 | 0.71 | 0.80 | 0.47 | 0.04 |
| docling | hybrid | 84 | 0.37 | 0.70 | 0.76 | 0.80 | 0.53 | 0.06 |
| docling | hybrid + prior | 84 | 0.42 | 0.69 | 0.79 | 0.83 | 0.56 | 0.06 |
| docling | hybrid + rerank minilm | 84 | 0.42 | 0.69 | 0.76 | 0.81 | 0.57 | 2.20 |
| docling | hybrid + prior + rerank minilm | 84 | 0.44 | 0.69 | 0.79 | 0.83 | 0.58 | 2.76 |
| docling | extractor context · baseline | 84 | – | – | – | 0.83 | – | 0.58 |
| docling | extractor context · default | 84 | – | – | – | 0.94 | – | 0.59 |
| pymupdf_baseline | hybrid | 84 | 0.35 | 0.55 | 0.70 | 0.86 | 0.49 | 0.07 |
| pymupdf_baseline | dense | 84 | 0.25 | 0.56 | 0.70 | 0.77 | 0.43 | 0.05 |
| pymupdf_baseline | bm25 | 84 | 0.29 | 0.56 | 0.73 | 0.83 | 0.47 | 0.01 |
| pymupdf_baseline | hybrid + prior + rerank minilm | 84 | 0.32 | 0.56 | 0.68 | 0.83 | 0.48 | 5.75 |

## Extraction (84 labelled KPI values)

Correct = within 1 % of the labelled value after normalization. `__fullpdf` = whole report sent to the model (long-context baseline).

| system | n_gt | found | correct | coverage | accuracy | precision | page_accuracy | verified_precision | input_tokens | output_tokens | cost_usd |
|---|---|---|---|---|---|---|---|---|---|---|---|
| claude-haiku-5-5 | 84 | 81 | 79 | 0.96 | 0.94 | 0.98 | 0.94 | 0.97 | 281376 | 30688 | 0.04 |
| claude-haiku-5-5__fullpdf | 28 | 27 | 25 | 0.96 | 0.89 | 0.93 | 0.93 | 1.00 | 1226652 | 3710 | 0.62 |
| claude-haiku-5-5 · same reports (orsted_2025, vestas_2025) | 28 | 27 | 25 | 0.96 | 0.89 | 0.93 | 0.96 | 0.92 | 97439 | 11005 | 0.02 |
| claude-haiku-5-5__fullpdf · same reports (orsted_2025, vestas_2025) | 28 | 27 | 25 | 0.96 | 0.89 | 0.93 | 0.93 | 1.00 | 1226652 | 3710 | 0.62 |
