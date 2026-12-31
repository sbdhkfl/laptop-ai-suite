---
license: apache-2.0
library_name: peft
pipeline_tag: text-generation
base_model: Qwen/Qwen2.5-0.5B-Instruct
tags:
  - math
  - reasoning
  - lora
  - peft
  - tiny
  - cpu-friendly
---

# Math Qwen Tiny

**Tiny step-by-step math reasoner (Qwen2.5-0.5B + LoRA)**

Part of the [Laptop AI Suite](https://github.com/sbdhkfl/laptop-ai-suite): 10 tiny models built on an Intel i7-1260P ultrabook with 16 GB RAM and no CUDA GPU.

## Model details

- **Base model / approach:** `Qwen/Qwen2.5-0.5B-Instruct`
- **Task:** Tiny step-by-step math reasoner (Qwen2.5-0.5B + LoRA)
- **Repo:** `sbdhkfl/math-qwen-tiny`

## Training metrics

- **base_model**: Qwen/Qwen2.5-0.5B-Instruct
- **steps**: 32
- **lr**: 0.0003
- **lora_rank**: 16
- **trainable_params**: 8798208
- **final_loss**: 0.08859
- **mean_last_8_loss**: 0.3996
- **train_seconds**: 556.5
- **train_rows**: 64

## Benchmark comparison

- **GSM8K test[:12], greedy exact final answer:** **8.3%** (1/12) vs base Qwen2.5-0.5B-Instruct 8.3%.
- **Top-model reference:** GSM8K — Llama 3.1 405B Instruct 96.8, Claude 3.5 Sonnet 96.4%, Qwen2.5-72B-Instruct 95.8 (different subset/prompting/protocol).
- [Full benchmark comparison](https://github.com/sbdhkfl/laptop-ai-suite/blob/master/reports/BENCHMARKS.md)

## Usage

```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
model = AutoPeftModelForCausalLM.from_pretrained("sbdhkfl/math-qwen-tiny")
tok = AutoTokenizer.from_pretrained("sbdhkfl/math-qwen-tiny")
msgs = [{"role": "user", "content": "Solve for x: 3x + 7 = 28."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
print(tok.decode(model.generate(ids, max_new_tokens=160)[0][ids.shape[1]:], skip_special_tokens=True))
```

## Notes & limitations

- Fine-tuned on 64 GSM8K solutions.
- Demo-scale: 32 CPU LoRA steps; verify arithmetic on anything important.

## Evaluation samples

```json
[
  {
    "prompt": "A store sells pencils in packs of 6. If Maya buys 4 packs and gives 5 pencils away, how many pencils does she have?",
    "response": "Maya has 4*6=<<4*6=24>>24 pencils.\nAfter giving away 5 pencils, she has 24-5=<<24-5=19>>19 pencils.\n\nFinal answer: 19"
  },
  {
    "prompt": "Solve for x: 3x + 7 = 28.",
    "response": "To solve the equation 3x + 7 = 28, subtract 7 from both sides of the equation to get rid of the constant term on the left side:\n3x + 7 - 7 = 28 - 7\n3x = 21\nNow divide both sides of the equation by 3 to isolate the variable x:\n3x / 3 = 21 / 3\nx = 7\nTherefore, the"
  }
]
```


## Reproducibility

Training code, data generators, metrics, and evaluation samples live at https://github.com/sbdhkfl/laptop-ai-suite.
