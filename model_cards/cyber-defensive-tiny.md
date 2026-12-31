---
license: apache-2.0
library_name: peft
pipeline_tag: text-generation
base_model: Qwen/Qwen2.5-0.5B-Instruct
tags:
  - cybersecurity
  - defensive-security
  - lora
  - peft
  - tiny
  - cpu-friendly
---

# Cyber Defensive Tiny

**Laptop-sized defensive cybersecurity assistant (Qwen2.5-0.5B + LoRA)**

Part of the [Laptop AI Suite](https://github.com/sbdhkfl/laptop-ai-suite): 10 tiny models built on an Intel i7-1260P ultrabook with 16 GB RAM and no CUDA GPU.

## Model details

- **Base model / approach:** `Qwen/Qwen2.5-0.5B-Instruct`
- **Task:** Laptop-sized defensive cybersecurity assistant (Qwen2.5-0.5B + LoRA)
- **Repo:** `sbdhkfl/cyber-defensive-tiny`

## Training metrics

- **base_model**: Qwen/Qwen2.5-0.5B-Instruct
- **steps**: 32
- **lr**: 0.0003
- **lora_rank**: 16
- **trainable_params**: 8798208
- **final_loss**: 3.685
- **mean_last_8_loss**: 3.478
- **train_seconds**: 339.4
- **train_rows**: 33

## Benchmark comparison

- **CyberMetric-80 (80 MCQ, zero-shot):** **48.8%** (39/80) vs base Qwen2.5-0.5B-Instruct 31.2%.
- **Top-model reference:** GPT-4o / GPT-4-turbo **96.25%**, Mixtral-8x7B-Instruct 92.50% on CyberMetric-80 (CyberMetric paper, https://arxiv.org/abs/2402.07688). Tiny demo-scale adapter; gap is large.
- [Full benchmark comparison](https://github.com/sbdhkfl/laptop-ai-suite/blob/master/reports/BENCHMARKS.md)

## Usage

```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
model = AutoPeftModelForCausalLM.from_pretrained("sbdhkfl/cyber-defensive-tiny")
tok = AutoTokenizer.from_pretrained("sbdhkfl/cyber-defensive-tiny")
msgs = [{"role": "system", "content": "You are a defensive cybersecurity assistant."},
        {"role": "user", "content": "How do I triage a suspicious login alert?"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
print(tok.decode(model.generate(ids, max_new_tokens=160)[0][ids.shape[1]:], skip_special_tokens=True))
```

## Notes & limitations

- Trained only for **defensive** security: hardening, detection, incident response, secure coding, recovery.
- Intentionally **not abliterated**: the adapter keeps refusal behaviour for offensive misuse.
- Demo-scale: 33 curated defensive Q&A examples, 32 CPU LoRA steps. Not a production security oracle.

## Evaluation samples

```json
[
  {
    "prompt": "A user reports a suspicious login alert from another country. What are the first defensive steps?",
    "response": "First of all, confirm that this alert is legitimate and does not contain any malware or malicious scripts. Next, isolate the affected system by using a forensic tool to identify where it resides on disk and how it is connected to the network. This will help you understand what actions were taken in the past. Then, use cloud-based log analysis tools to check for similar alerts from other countries. If the alert doesn't correlate with known threats, consider blocking connections from that IP address. Finally, review logs for any suspicious activity, such as unusual outbound traffic or unexpected changes in service credentials, and take appropriate action"
  },
  {
    "prompt": "How should I harden an internet-facing Linux server?",
    "response": "First off, make sure you have an adequate firewall rule set up to prevent untrusted network traffic from reaching your server. Use a static or dynamic IP address for the server and keep it updated to avoid exposing any internal ports.\n\nUse SSH instead of RDP/SSH/Telnet if possible, as they can be more secure and isolated from the host machine.\n\nEnable SELinux on the server, but limit the number of users with privileged privileges in the security context. This way, only users who need it can gain access to the system.\n\nMake sure that all running services use authentication mechanisms like SSH key"
  }
]
```


## Reproducibility

Training code, data generators, metrics, and evaluation samples live at https://github.com/sbdhkfl/laptop-ai-suite.
