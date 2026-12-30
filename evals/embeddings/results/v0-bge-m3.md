# Embedding eval: bge-m3

- Run at: 2026-12-29T15:51:09+00:00
- Questions: 20 (v0.yaml)
- Query format: `{query}`
- Searched: 123 chunks of 75 public documents (every version)
- Chunking: recursive, at most 300 tokens
- Vector dimension: 1024
- Embedding time: 35.3 ms per chunk, in batches, without loading the model

## Metrics

Recall@5: questions with a chunk of an expected document in the top 5. MRR: mean of 1 / rank of the first such chunk, over the full ranking.

| Questions | Recall@5 | MRR |
|---|---:|---:|
| All | 19/20 (95%) | 0.88 |
| Language: mk | 13/14 (93%) | 0.86 |
| Language: en | 3/3 (100%) | 0.83 |
| Language: sq | 3/3 (100%) | 1.00 |
| Script: cyrillic | 9/10 (90%) | 0.86 |
| Script: latin | 10/10 (100%) | 0.90 |

## Misses (1)

| id | question | language / script | expected | ranked first (similarity) | rank of expected | note |
|---|---|---|---|---|---:|---|
| q02 | Колку ме чини интернет ако одам во Србија? | mk / cyrillic | roaming-zones, roaming-zone-region | tariff-start v1 (0.59) | 20 |  |
