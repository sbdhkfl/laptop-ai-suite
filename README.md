# Laptop AI Suite — 10 tiny models built on an ultrabook

A reproducible suite of **10 laptop-sized AI models**, one per task, trained/fine-tuned on a normal Windows ultrabook with **no CUDA GPU**:

- CPU: 12th Gen Intel Core i7-1260P (12 cores / 16 threads)
- RAM: 16 GB (15.6 GB usable)
- GPU: Intel Iris Xe integrated graphics (not used for training)
- Training stack: CPU-only PyTorch 2.16 + Transformers/PEFT/Diffusers/Sentence-Transformers

Every artifact is published under **[huggingface.co/sbdhkfl](https://huggingface.co/sbdhkfl)** and this repository contains the exact data generators, training scripts, evaluation samples, metrics, and model cards.

> **Important:** these are *small, demo-scale* models chosen to fit an ultrabook. They are trained with tiny CPU budgets (dozens of steps, small public/curated datasets) and are meant as practical building blocks and reproducible starter kits, not frontier models. Every limitation is documented on the model cards.

## The 10 models

| # | Task | Model | Base / approach | Fit on laptop |
|---|------|-------|-----------------|---------------|
| 1 | Defensive cybersecurity assistant | [`sbdhkfl/cyber-defensive-tiny`](https://huggingface.co/sbdhkfl/cyber-defensive-tiny) | Qwen2.5-0.5B-Instruct + LoRA (defensive-only, safety retained) | Adapter ~35 MB; runs on CPU |
| 2 | Text-to-speech | [`sbdhkfl/tts-speecht5-tiny`](https://huggingface.co/sbdhkfl/tts-speecht5-tiny) | SpeechT5 (110M) fine-tuned + HiFi-GAN vocoder | ~500 MB fp32; CPU real-time-ish |
| 3 | Vision-language captioning | [`sbdhkfl/vision-blip-tiny`](https://huggingface.co/sbdhkfl/vision-blip-tiny) | BLIP base (223M) + LoRA | Adapter ~5 MB + base; CPU |
| 4 | Image generation | [`sbdhkfl/image-tiny-diffusion`](https://huggingface.co/sbdhkfl/image-tiny-diffusion) | Tiny UNet (702k params) DDPM/DDIM trained from scratch on 32×32 CIFAR-10 | 702k params; seconds on CPU |
| 5 | Agentic tool-use | [`sbdhkfl/agentic-qwen-tiny`](https://huggingface.co/sbdhkfl/agentic-qwen-tiny) | Qwen2.5-0.5B-Instruct + LoRA on agentic trajectories only | Adapter ~35 MB; CPU |
| 6 | Code completion | [`sbdhkfl/code-qwen-tiny`](https://huggingface.co/sbdhkfl/code-qwen-tiny) | Qwen2.5-Coder-0.5B-Instruct + LoRA | Adapter ~35 MB; CPU |
| 7 | Intent / task router | [`sbdhkfl/router-distilbert-tiny`](https://huggingface.co/sbdhkfl/router-distilbert-tiny) | DistilBERT (66M) fine-tuned on Banking77 intents | ~260 MB; fast on CPU |
| 8 | Text embeddings | [`sbdhkfl/embed-minilm-tiny`](https://huggingface.co/sbdhkfl/embed-minilm-tiny) | all-MiniLM-L6-v2 fine-tuned on NLI entailment pairs | ~90 MB; milliseconds on CPU |
| 9 | Speech-to-text | [`sbdhkfl/whisper-tiny-stt`](https://huggingface.co/sbdhkfl/whisper-tiny-stt) | Whisper-tiny (39M) fine-tuned on LibriSpeech dummy | ~150 MB; CPU |
| 10 | Math reasoning | [`sbdhkfl/math-qwen-tiny`](https://huggingface.co/sbdhkfl/math-qwen-tiny) | Qwen2.5-0.5B-Instruct + LoRA on GSM8K subset | Adapter ~35 MB; CPU |

## Results at a glance

Full reports: [`reports/EVALUATION.md`](reports/EVALUATION.md), [`reports/BENCHMARKS.md`](reports/BENCHMARKS.md) (our scores compared with top-model published numbers), raw metrics [`reports/metrics.json`](reports/metrics.json) & [`reports/benchmarks.json`](reports/benchmarks.json), generated cards [`model_cards/`](model_cards/).

| Model | Headline benchmark result |
|---|---|
| `router-distilbert-tiny` | **76.0%** accuracy / 0.748 macro-F1 on the full Banking77 test set (3,080 examples, 77 intents) after fixing the label-order training bug and retraining class-balanced |
| `whisper-tiny-stt` | see [`reports/BENCHMARKS.md`](reports/BENCHMARKS.md) for LibriSpeech test-clean test[:24] WER vs base whisper-tiny |
| `embed-minilm-tiny` | Spearman **0.818** on STSBenchmark test (1,379 pairs; base MiniLM 0.820) |
| `code-qwen-tiny` | **0/12 pass@1** on held-out HumanEval 64–75 (base 0/12 under same prompt; demo-scale LoRA) |
| `math-qwen-tiny` | **8.3%** (1/12) exact match on GSM8K test[:12] (base 8.3%) |
| `agentic-qwen-tiny` | Local 12-prompt eval: parse **91.7%**, tool name **50.0%**, exact call **33.3%** (base 8.3%/8.3%/0%) |
| `cyber-defensive-tiny` | **48.8%** (39/80) on CyberMetric-80 vs base 31.3%; defensive-only, refusals retained (not abliterated) |
| `tts-speecht5-tiny` | Round-trip WER **41.4%** on 8 held-out sentences vs base SpeechT5 19.4% (24-step fine-tune degraded it) |
| `vision-blip-tiny` | Held-out 30 synthetic images: exact caption **33.3%** (base 0%); shape 96.7%, colour 100%, background 100%, count 33.3% |
| `image-tiny-diffusion` | CIFAR-10 32×32 FID **303.47** (512 generated vs 2,048 test images; educational demo) |

**Benchmark caveats:** these are demo-scale models evaluated on local/subset protocols; top-model reference numbers in [`reports/BENCHMARKS.md`](reports/BENCHMARKS.md) come from published papers/leaderboards and are not directly apples-to-apples. See that report for exact protocols, sources, and failures/regressions (including the router fix and TTS regression).

Total pure CPU training time across all 10 models: roughly **60 minutes** on the laptop.

### Defensive-cyber scope

Model #1 is trained for **defensive security** (hardening, detection, incident response, secure coding, recovery) and keeps refusal behaviour for offensive requests. It is intentionally **not** an "abliterated" model: removing safety guardrails from a cyber model would primarily help offensive misuse, so that variant was not produced.

## Repository layout

```
suite/
  common.py            shared paths, model repo names, metrics logger
  data.py              curated defensive-cyber Q&A + synthetic agentic trajectories
  train_sft.py         generic CPU LoRA SFT for cyber/agentic/code/math
  train_classifier.py  BERT-tiny intent router (Banking77)
  train_embed.py       MiniLM embedding fine-tune (all-NLI pairs)
  train_diffusion.py   from-scratch tiny diffusion model (CIFAR-10 32x32)
  train_vision.py      BLIP LoRA captioner (synthetic shapes dataset)
  train_whisper.py     Whisper-tiny STT fine-tune
  train_tts.py         SpeechT5 fine-tune + HiFi-GAN sample synthesis
  benchmark_all.py     reproducible local benchmark suite + published top-model comparison data
  make_cards.py        generates model cards from metrics/samples/benchmarks
  upload_hf.py         creates HF repos and uploads model folders
outputs/               trained weights/adapters + logs
reports/               metrics.json, qualitative samples, sample images/audio
```

## Reproduce

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

.\.venv\Scripts\python.exe -m suite.train_sft --task cyber --steps 32
.\.venv\Scripts\python.exe -m suite.train_sft --task agentic --steps 32
.\.venv\Scripts\python.exe -m suite.train_sft --task code --steps 32
.\.venv\Scripts\python.exe -m suite.train_sft --task math --steps 32
.\.venv\Scripts\python.exe -m suite.train_classifier
.\.venv\Scripts\python.exe -m suite.train_embed
.\.venv\Scripts\python.exe -m suite.train_diffusion
.\.venv\Scripts\python.exe -m suite.train_vision
.\.venv\Scripts\python.exe -m suite.train_whisper
.\.venv\Scripts\python.exe -m suite.train_tts

.\.venv\Scripts\python.exe -m suite.make_cards
.\.venv\Scripts\python.exe -m suite.upload_hf

# benchmarks (CPU; subset sizes are configurable)
.\.venv\Scripts\python.exe -m suite.benchmark_all --tasks all
```

All scripts default to CPU, fix random seeds, and log metrics to `reports/metrics.json`.

## Hardware feasibility

- Largest trained full model: BLIP base (223M) with LoRA; largest saved full fine-tune: SpeechT5 (~110M, ~500 MB fp32).
- Largest transformer used for fine-tuning: 0.5B parameters, loaded in fp32 (~2 GB RAM) with a ~9M-parameter LoRA adapter; measured peak process RAM stays well within 16 GB.
- Diffusers sample model: ~2M params; batch-32 training on 32×32 images runs on CPU in a couple of minutes.
- No cloud GPU, no paid API, no external training service was used.

## Companion agent harness

The agentic model (#5) pairs with **[Aegis](https://github.com/sbdhkfl/aegis-agent-harness)**, an original MIT-licensed agent harness **and local desktop-style web app** inspired by an architectural study of OpenCode 2.3.2 and DeepSeek Harness 0.3.0-rc.4 (read-only analysis; no proprietary source or prompts copied). Aegis v0.2.0 includes:

- ReAct loop, workspace-sandboxed file/shell tools, parallel-safe tool batches, subagents, policies/approvals, context compaction, JSONL session persistence and an MCP client.
- An offline-capable mock provider plus OpenAI-compatible SSE provider via env vars.
- **Standalone Windows desktop app** — download `Aegis-0.3.0-Windows-x64-Portable.exe` from [GitHub Releases](https://github.com/sbdhkfl/aegis-agent-harness/releases/tag/v0.3.0) and double-click. It opens a native **Aegis Agent** window (no browser, no IP/URL, no Python install needed), with streaming chat, tool timeline, plan/context/session sidebar, mode selector, approval modal, session resume, and an offline mock demo.
- **`aegis app` / `aegis desktop`** from the Python package for browser mode or the cross-platform native window. 127 tests pass (1 Windows symlink test skipped).

```powershell
# Option 1: download and run the Windows release exe
.\Aegis-0.3.0-Windows-x64-Portable.exe --mock

# Option 2: install the Python package
pip install git+https://github.com/sbdhkfl/aegis-agent-harness
aegis desktop --mock      # native desktop window
aegis app --mock          # local browser mode
aegis run "Create hello.txt containing hello" --mock --mode auto-edit
```

## Storage footprint

The entire project — workspace, generated weights, and local Hugging Face cache — is kept far below the **50 GB** budget (`reports/storage_report.txt` records the latest measurement; it was ~15 GB after training and benchmark downloads). Published weights live on the Hub, so the GitHub repo stays tiny.

## Safety & licensing

- Code in this repository is MIT licensed.
- Each model inherits the license and usage terms of its base model (see individual model cards). Datasets remain subject to their own licenses.
- The defensive-cyber model is restricted to defensive/authorized use and retains refusal behaviour.
