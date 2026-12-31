---
license: apache-2.0
library_name: sentence-transformers
pipeline_tag: sentence-similarity
base_model: sentence-transformers/all-MiniLM-L6-v2
tags:
  - embeddings
  - sentence-transformers
  - semantic-search
  - tiny
  - cpu-friendly
---

# Embed MiniLM Tiny

**Laptop embedding model fine-tuned for semantic search**

Part of the [Laptop AI Suite](https://github.com/sbdhkfl/laptop-ai-suite): 10 tiny models built on an Intel i7-1260P ultrabook with 16 GB RAM and no CUDA GPU.

## Model details

- **Base model / approach:** `sentence-transformers/all-MiniLM-L6-v2`
- **Task:** Laptop embedding model fine-tuned for semantic search
- **Repo:** `sbdhkfl/embed-minilm-tiny`

## Training metrics

- **base_model**: sentence-transformers/all-MiniLM-L6-v2
- **dataset**: sentence-transformers/all-nli (pair, anchor/positive)
- **train_pairs**: 2500
- **steps**: 60
- **final_loss**: 0.2001
- **eval_top1**: [0, 1, 2, 3]
- **eval_top1_accuracy**: 1
- **train_seconds**: 138.1

## Benchmark comparison

- **STSBenchmark STS test split (1,379 pairs):** Spearman **0.818** vs base all-MiniLM-L6-v2 0.820.
- **Top-model reference:** MTEB Eng v2 mean task score — Qwen3-Embedding-8B 75.22, Gemini Embedding 73.30, NV-Embed-v2 69.81; base all-MiniLM-L6-v2 56.26 on the older 56-task MTEB (different MTEB versions/metric; our NLI fine-tune slightly lowers STS-B vs base).
- [Full benchmark comparison](https://github.com/sbdhkfl/laptop-ai-suite/blob/master/reports/BENCHMARKS.md)

## Usage

```python
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("sbdhkfl/embed-minilm-tiny")
v = m.encode(["reset my password", "I forgot my login"], normalize_embeddings=True)
print(float(v[0] @ v[1]))
```

## Notes & limitations

- Fine-tuned with MultipleNegativesRankingLoss on 2,500 entailment pairs from all-NLI.
- Tiny (~90 MB) and fast on CPU; evaluate on your own retrieval domain.

## Evaluation samples

```json
[
  {
    "query": "reset my password",
    "best_passage": "I forgot my login credentials",
    "score": 0.6796308755874634
  },
  {
    "query": "my card was stolen",
    "best_passage": "I need to block my credit card",
    "score": 0.48964351415634155
  },
  {
    "query": "transfer money to a friend",
    "best_passage": "send funds to another person",
    "score": 0.6566839814186096
  },
  {
    "query": "what is the exchange rate",
    "best_passage": "currency conversion rate",
    "score": 0.6475779414176941
  }
]
```


## Reproducibility

Training code, data generators, metrics, and evaluation samples live at https://github.com/sbdhkfl/laptop-ai-suite.
