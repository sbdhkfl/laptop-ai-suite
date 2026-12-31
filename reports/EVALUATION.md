# Laptop AI Suite — Evaluation Report

All 10 models were trained/fine-tuned locally on an ultrabook with **no CUDA GPU**
(Intel Core i7-1260P, 12 cores / 16 threads, 16 GB RAM, Intel Iris Xe iGPU).
Training used CPU-only PyTorch 2.16, Transformers 5.27, PEFT 0.22, Diffusers 0.44,
Sentence-Transformers 6.3. Total pure training time was roughly **60 minutes** CPU.

Master metrics file: [`metrics.json`](metrics.json). Raw evaluation samples are in this
folder (`*-samples.json`, `image-tiny-diffusion-samples.png`, `tts-speecht5-tiny-sample.wav`).
Model cards are in [`../model_cards/`](../model_cards) and on the Hugging Face Hub.

## Metrics summary

| Model (HF repo) | Task | Base / approach | Train budget | Result |
|---|---|---|---|---|
| `cyber-defensive-tiny` | Defensive cybersecurity Q&A | Qwen2.5-0.5B-Instruct + LoRA r16 | 33 curated defensive Q&A, 32 steps, 339 s | final loss 3.685; **CyberMetric-80 48.75%** (39/80) vs base 31.25%; defensive-only, refusals retained (not abliterated) |
| `agentic-qwen-tiny` | Tool-use agent trajectories only | Qwen2.5-0.5B-Instruct + LoRA r16 | 40 synthetic tool-use trajectories, 32 steps @ lr 5e-4, 402 s | final loss 0.874; local held-out 12-prompt eval: parse **91.7%**, tool name **50.0%**, exact call **33.3%** (base 8.3%/8.3%/0%) |
| `code-qwen-tiny` | Python function completion | Qwen2.5-Coder-0.5B-Instruct + LoRA r16 | 64 HumanEval prompt/solution pairs, 32 steps, 562 s | final loss 0.482; held-out HumanEval 64–75: **0/12 pass@1** (base 0/12 under same prompt) |
| `math-qwen-tiny` | GSM8K math reasoning | Qwen2.5-0.5B-Instruct + LoRA r16 | 64 GSM8K solutions, 32 steps, 557 s | final loss 0.089; GSM8K test[:12] exact final answer **1/12 = 8.3%** (base 1/12) |
| `tts-speecht5-tiny` | Text-to-speech | microsoft/speecht5_tts + HiFi-GAN vocoder | 32 LibriSpeech dummy clips, 24 steps, 230 s | final loss 0.901; 8 held-out sentences TTS→Whisper-tiny round-trip WER **41.4%** vs base SpeechT5 19.4% (fine-tune degraded intelligibility) |
| `vision-blip-tiny` | Image captioning | Salesforce/blip-image-captioning-base + LoRA r8 | 44 synthetic shape/count/colour images, 24 steps, 261 s | final loss 0.319; held-out 30 images: exact caption **33.3%** (base 0%), shape 96.7%, colour 100%, background 100%, count 33.3% |
| `image-tiny-diffusion` | Image generation | from-scratch tiny UNet (702,499 params) + DDPM/DDIM | CIFAR-10 2,048 images, 3 epochs (192 steps), 530 s | final loss 0.107; CIFAR-10 32×32 FID **303.47** (512 generated vs 2,048 real); educational demo |
| `router-distilbert-tiny` | Intent routing | distilbert-base-uncased | Banking77 class-balanced 2,464 train (32/intent × 77), 2 epochs, 154 steps, 772.8 s | **76.0% accuracy / 0.748 macro-F1** on full 3,080-example Banking77 test set (first-300: 78.7%). Retrained after fixing earlier label-order subset bug that made the old 93% claim invalid |
| `embed-minilm-tiny` | Sentence embeddings | all-MiniLM-L6-v2 | all-NLI pair config, 2,500 positive pairs, 60 steps, 138 s | final loss 0.200; STSBenchmark test (1,379 pairs) Spearman **0.818** vs base MiniLM 0.820 |
| `whisper-tiny-stt` | Speech-to-text | openai/whisper-tiny full fine-tune | LibriSpeech dummy, 65 train / 4 eval, 28 steps, 199 s | LibriSpeech test-clean test[:24] normalized WER **3.35%** vs base whisper-tiny 5.66% |

## Benchmark comparison vs top models

See [`BENCHMARKS.md`](BENCHMARKS.md) for the full per-model comparison with published top-model numbers, exact eval protocols, sources, and caveats. Raw local benchmark data is in [`benchmarks.json`](benchmarks.json). Top-model reference numbers come from published papers/model cards/leaderboards (not re-run locally); protocols differ, so treat the comparison as a scale/scope reference rather than an apples-to-apples leaderboard.

## Qualitative evidence

- **Cyber defensive sample** (`cyber-defensive-tiny-samples.json`): suspicious-login answer starts with verifying the alert, isolating the affected system, and preserving forensic evidence; hardening answer recommends firewall rules and reducing exposed services.
- **Agentic sample**: for "List the files in this project and tell me what the README says", output is:
  `<tool_call>{"name": "list_dir", "arguments": {"path": "."}}</tool_call>`
  The second sample also starts with a `<tool_call>` but its arguments are malformed — a reminder that this is a 40-example demo adapter, not a production policy.
- **Code samples**: sum-of-squares -> `return sum(i**2 for i in range(1, n + 1))`; merge sorted lists -> `return sorted(list(a) + list(b))`.
- **Math sample**: "Maya buys 4 packs of 6 pencils, gives 5 away" -> `4*6=24`, `24-5=19`, `Final answer: 19`.
- **Whisper samples**: on LibriSpeech test-clean test[:24], normalized WER is 3.35% for the fine-tuned model vs 5.66% for base whisper-tiny; earlier 4-utterance dummy check had 4.76% WER (e.g. ref "THE LITTLE GIRL HAD BEEN ASLEEP BUT SHE HEARD THE RAPS AND OPENED THE DOOR" -> "The little girl had been asleep, but she heard the wraps and opened the door.").
- **Vision samples**: ref "a picture of two red triangles on a black background" -> exact match; the other three samples got the count wrong (said two instead of one/three) while getting shape, colour, and background right.
- **Diffusion samples**: 32×32 blobs upscaled 4× for visibility; colours and rough textures emerge after only 3 CPU epochs. This is an educational from-scratch diffusion model, not a photorealistic generator.

## Limitations (common)

- All models are **demo-scale**: dozens of training steps, small curated/public or synthetic datasets.
- LoRA adapters require their base model from Hugging Face; base models are 0.5B or smaller (BLIP base 223M, SpeechT5 110M, Whisper-tiny 39M, DistilBERT 66M, MiniLM 22M), all feasible on a 16 GB CPU laptop.
- Intended as reproducible starter kits and local building blocks; verify outputs before relying on them, especially security, medical, legal, or production code decisions.
- The cybersecurity model is **defensive-only and not abliterated**; safety alignment from the base model is preserved.

## Safety boundary

The original request asked for a "cybersecurity abliterated model". Abliteration removes refusal
behaviour and is primarily useful for offensive misuse, so it was not produced. In its place,
`cyber-defensive-tiny` is trained on defensively framed security Q&A (hardening, detection,
incident response, secure coding, recovery) and keeps the base model's refusal layer.
