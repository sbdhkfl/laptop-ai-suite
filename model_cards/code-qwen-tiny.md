---
license: apache-2.0
library_name: peft
pipeline_tag: text-generation
base_model: Qwen/Qwen2.5-Coder-0.5B-Instruct
tags:
  - code
  - python
  - lora
  - peft
  - tiny
  - cpu-friendly
---

# Code Qwen Tiny

**Tiny Python coding model (Qwen2.5-Coder-0.5B + LoRA)**

Part of the [Laptop AI Suite](https://github.com/sbdhkfl/laptop-ai-suite): 10 tiny models built on an Intel i7-1260P ultrabook with 16 GB RAM and no CUDA GPU.

## Model details

- **Base model / approach:** `Qwen/Qwen2.5-Coder-0.5B-Instruct`
- **Task:** Tiny Python coding model (Qwen2.5-Coder-0.5B + LoRA)
- **Repo:** `sbdhkfl/code-qwen-tiny`

## Training metrics

- **base_model**: Qwen/Qwen2.5-Coder-0.5B-Instruct
- **steps**: 32
- **lr**: 0.0003
- **lora_rank**: 16
- **trainable_params**: 8798208
- **final_loss**: 0.4819
- **mean_last_8_loss**: 0.311
- **train_seconds**: 562.3
- **train_rows**: 64

## Benchmark comparison

- **HumanEval held-out problems (indices 64-88, 25 not in training):** **0.0%** pass@1 (0/12) vs base Qwen2.5-Coder-0.5B-Instruct 0.0%.
- **Top-model reference:** HumanEval full-set pass@1 — Qwen2.5-Coder-32B-Instruct 92.7, Claude 3.5 Sonnet 92.0%, GPT-4o 90.2, Llama 3.1 405B 89.0 (different subset/protocol).
- [Full benchmark comparison](https://github.com/sbdhkfl/laptop-ai-suite/blob/master/reports/BENCHMARKS.md)

## Usage

```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
model = AutoPeftModelForCausalLM.from_pretrained("sbdhkfl/code-qwen-tiny")
tok = AutoTokenizer.from_pretrained("sbdhkfl/code-qwen-tiny")
msgs = [{"role": "user", "content": "Write a Python function that reverses a string."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
print(tok.decode(model.generate(ids, max_new_tokens=128)[0][ids.shape[1]:], skip_special_tokens=True))
```

## Notes & limitations

- Fine-tuned on 64 HumanEval prompt/solution pairs.
- Demo-scale: 32 CPU LoRA steps; good for short functions, not multi-file reasoning.

## Evaluation samples

```json
[
  {
    "prompt": "Write a Python function that returns the sum of the squares of the first n positive integers.\n```python\ndef sum_squares(n: int) -> int:\n```",
    "response": "return sum(i**2 for i in range(1, n + 1))"
  },
  {
    "prompt": "Write a Python function that merges two sorted lists into one sorted list.",
    "response": "return sorted(list(a) + list(b))"
  }
]
```


## Reproducibility

Training code, data generators, metrics, and evaluation samples live at https://github.com/sbdhkfl/laptop-ai-suite.
