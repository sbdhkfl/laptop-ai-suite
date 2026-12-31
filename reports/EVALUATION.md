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
| `cyber-defensive-tiny` | Defensive cybersecurity Q&A | Qwen2.5-0.5B-Instruct + LoRA r16 | 33 curated defensive Q&A, 32 steps, 339 s | final loss 3.685; qualitative answers defensive and actionable; retains refusal behaviour for offensive requests |
| `agentic-qwen-tiny` | Tool-use agent trajectories only | Qwen2.5-0.5B-Instruct + LoRA r16 | 40 synthetic tool-use trajectories, 32 steps @ lr 5e-4, 402 s | final loss 0.874; emits `<tool_call>{"name":...}</tool_call>` format; demo-scale reliability |
| `code-qwen-tiny` | Python function completion | Qwen2.5-Coder-0.5B-Instruct + LoRA r16 | 64 HumanEval prompt/solution pairs, 32 steps, 562 s | final loss 0.482, mean last-8 0.311; both qualitative samples produced correct code |
| `math-qwen-tiny` | GSM8K math reasoning | Qwen2.5-0.5B-Instruct + LoRA r16 | 64 GSM8K solutions, 32 steps, 557 s | final loss 0.089; solved qualitative arithmetic question (19 pencils) with step-by-step trace |
| `tts-speecht5-tiny` | Text-to-speech | microsoft/speecht5_tts + HiFi-GAN vocoder | 32 LibriSpeech dummy clips, 24 steps, 230 s | final loss 0.901; synthesized 7.26 s audio sample (`tts-speecht5-tiny-sample.wav`) |
| `vision-blip-tiny` | Image captioning | Salesforce/blip-image-captioning-base + LoRA r8 | 44 synthetic shape/count/colour images, 24 steps, 261 s | final loss 0.319; learned shape/colour/background captions; count is sometimes off (1/4 exact count in 4 held-out samples) |
| `image-tiny-diffusion` | Image generation | from-scratch tiny UNet (702,499 params) + DDPM/DDIM | CIFAR-10 2,048 images, 3 epochs (192 steps), 530 s | final loss 0.107; produces 32×32 blurry/coloured samples (see `image-tiny-diffusion-samples.png`) |
| `router-distilbert-tiny` | Intent routing | distilbert-base-uncased | Banking77 1,800 train, 90 steps, 381 s | **93.0% accuracy** on 300-example test subset; final loss 0.237 |
| `embed-minilm-tiny` | Sentence embeddings | all-MiniLM-L6-v2 | all-NLI pair config, 2,500 positive pairs, 60 steps, 138 s | final loss 0.200; 4/4 top-1 on a small domain demo |
| `whisper-tiny-stt` | Speech-to-text | openai/whisper-tiny full fine-tune | LibriSpeech dummy, 65 train / 4 eval, 28 steps, 199 s | **4.76% normalized WER** (case/punctuation-normalized) on 4 held-out utterances |

## Qualitative evidence

- **Cyber defensive sample** (`cyber-defensive-tiny-samples.json`): suspicious-login answer starts with verifying the alert, isolating the affected system, and preserving forensic evidence; hardening answer recommends firewall rules and reducing exposed services.
- **Agentic sample**: for "List the files in this project and tell me what the README says", output is:
  `<tool_call>{"name": "list_dir", "arguments": {"path": "."}}</tool_call>`
  The second sample also starts with a `<tool_call>` but its arguments are malformed — a reminder that this is a 40-example demo adapter, not a production policy.
- **Code samples**: sum-of-squares -> `return sum(i**2 for i in range(1, n + 1))`; merge sorted lists -> `return sorted(list(a) + list(b))`.
- **Math sample**: "Maya buys 4 packs of 6 pencils, gives 5 away" -> `4*6=24`, `24-5=19`, `Final answer: 19`.
- **Whisper samples**: e.g. ref "THE LITTLE GIRL HAD BEEN ASLEEP BUT SHE HEARD THE RAPS AND OPENED THE DOOR" -> "The little girl had been asleep, but she heard the wraps and opened the door." (2 word substitutions across 4 utterances after normalization).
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
