---
license: apache-2.0
library_name: peft
pipeline_tag: text-generation
base_model: Qwen/Qwen2.5-0.5B-Instruct
tags:
  - agent
  - tool-use
  - function-calling
  - lora
  - peft
  - tiny
  - cpu-friendly
---

# Agentic Qwen Tiny

**Tiny tool-use agent fine-tuned exclusively on agentic trajectories**

Part of the [Laptop AI Suite](https://github.com/sbdhkfl/laptop-ai-suite): 10 tiny models built on an Intel i7-1260P ultrabook with 16 GB RAM and no CUDA GPU.

## Model details

- **Base model / approach:** `Qwen/Qwen2.5-0.5B-Instruct`
- **Task:** Tiny tool-use agent fine-tuned exclusively on agentic trajectories
- **Repo:** `sbdhkfl/agentic-qwen-tiny`

## Training metrics

- **base_model**: Qwen/Qwen2.5-0.5B-Instruct
- **steps**: 32
- **lr**: 0.0005
- **lora_rank**: 16
- **trainable_params**: 8798208
- **final_loss**: 0.8743
- **mean_last_8_loss**: 0.7201
- **train_seconds**: 401.9
- **train_rows**: 40

## Benchmark comparison

- **Local held-out tool-call eval (12 prompts):** parse 91.7%, tool name 50.0%, exact call 33.3%; base Qwen2.5-0.5B-Instruct 8.3%/8.3%/0.0%.
- **Top-model reference:** BFCL V4 overall accuracy (different benchmark/protocol) — Claude-Opus-4-5 77.47%, Claude-Sonnet-4-5 73.24%, Gemini-3-Pro-Preview 72.51% (https://gorilla.cs.berkeley.edu/leaderboard.html).
- [Full benchmark comparison](https://github.com/sbdhkfl/laptop-ai-suite/blob/master/reports/BENCHMARKS.md)

## Usage

```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
model = AutoPeftModelForCausalLM.from_pretrained("sbdhkfl/agentic-qwen-tiny")
tok = AutoTokenizer.from_pretrained("sbdhkfl/agentic-qwen-tiny")
# Use the tool-call format documented in this card:
# <tool_call>{"name": "...", "arguments": {...}}</tool_call>
```

## Notes & limitations

- Trained **only** on synthetic agentic tool-use trajectories (list/read/write/edit/grep/shell tools, error recovery, multi-step tasks).
- Expected output format: `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`; tool output is fed back inside `<tool_response>...</tool_response>`.
- Demo-scale: 40 synthetic trajectories, 32 CPU LoRA steps (all assistant turns, including `<tool_call>` turns, are supervised). The adapter is a behaviour primer, not a complete agent runtime.

## Evaluation samples

```json
[
  {
    "prompt": "List the files in this project and tell me what the README says.",
    "response": "<tool_call>{\"name\": \"list_dir\", \"arguments\": {\"path\": \".\"}}</tool_call>"
  },
  {
    "prompt": "Find every TODO comment in the codebase and summarize where they are.",
    "response": "<tool_call>{\"name\": \"grep\",\"arguments\":{\"pattern\":\"TODO.*\\\\b|TODO\\\\b*\\\\b|TODO.*\\\\b|TODO\\\\b*\\\\b\",\"path\":\"/\"},\"summary\":\"found TODOs in 25 lines of code: \\n\\n\\tTODO: Add docstring for new function.\\n\\n\\tTODO: Fix typos.\\n\\n\\tTODO: Add unit tests.\"}}</tool_call>"
  }
]
```


## Reproducibility

Training code, data generators, metrics, and evaluation samples live at https://github.com/sbdhkfl/laptop-ai-suite.
