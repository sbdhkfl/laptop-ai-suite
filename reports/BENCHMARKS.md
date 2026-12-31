# Laptop AI Suite — Benchmarks Compared With Top Models

**Evaluated:** 2026-12-31 on the laptop CPU only (Intel Core i7-1260P, 16 GB RAM, no CUDA GPU).

This report puts each of the 10 laptop-sized models next to published numbers for top/reference models.
Two kinds of numbers appear here:

1. **Our local results** — measured by `suite/benchmark_all.py` on this laptop, with the exact eval set/subset and protocol stated below. Raw data is in `reports/benchmarks.json` and `reports/*-benchmark-samples.json`.
2. **Top-model reference numbers** — taken from published papers, model cards, and leaderboards (accessed 2026-12-31). They were **not** re-run locally (Hugging Face Inference Providers returned 403 for the available OAuth token, and the models are far larger than this laptop can run).

> **Read this first — not an apples-to-apples leaderboard.** Our models are demo-scale (24–154 CPU training steps, tiny/curated/synthetic datasets, 0.5B-or-smaller bases), and several are evaluated on local held-out or subset protocols. Top-model numbers come from full standard benchmarks with different prompting/decoding/sample sizes. A gap here measures the scale/scope gap; it does **not** claim our models match frontier systems. Where the same benchmark is used (CyberMetric-80, Banking77 full test, STSBenchmark test split), protocol differences are still noted.

## Summary table

| # | Our model | What we measured (our result) | Small/base reference | Top-model published reference | Same benchmark? |
|---|---|---|---|---|---|
| 1 | `cyber-defensive-tiny` | CyberMetric-80, zero-shot MCQ: **48.8%** (39/80) | Qwen2.5-0.5B base: 31.3% (25/80) | GPT-4o / GPT-4-turbo **96.25%**; Mixtral-8x7B-Instruct 92.50% | Same benchmark, different prompting |
| 2 | `agentic-qwen-tiny` | Local 12-prompt tool-call eval: parse **91.7%**, tool name **50.0%**, exact call **33.3%** | Qwen2.5-0.5B base: 8.3% / 8.3% / 0.0% | BFCL V4 overall: Claude-Opus-4-5 **77.47%**, Claude-Sonnet-4-5 73.24% | Different benchmark |
| 3 | `code-qwen-tiny` | HumanEval held-out 12 problems (64–75): **0.0% pass@1** (0/12) | Qwen2.5-Coder-0.5B base: 0.0% (0/12) | HumanEval pass@1: Qwen2.5-Coder-32B-Instruct **92.7**, Claude 3.5 Sonnet 92.0% | Different subset/protocol |
| 4 | `math-qwen-tiny` | GSM8K test[:12] exact final answer: **8.3%** (1/12) | Qwen2.5-0.5B base: 8.3% (1/12) | GSM8K: Llama 3.1 405B Instruct **96.8**, Claude 3.5 Sonnet 96.4% | Different subset/prompting |
| 5 | `tts-speecht5-tiny` | Held-out 8 sentences, TTS→Whisper-tiny round-trip WER: **41.4%** | SpeechT5 base: 19.4% | MOS: SpeechT5 3.65, VITS **4.43**, StyleTTS 2 4.15; TTS Arena V2 top Elo **1694** | Different metric |
| 6 | `vision-blip-tiny` | Held-out 30 synthetic images: exact caption **33.3%**, shape 96.7%, colour 100%, background 100%, count 33.3% | BLIP base: 0.0% exact; 53.3% shape / 90% colour / 46.7% bg / 10% count | COCO Karpathy CIDEr: BLIP-2 **145.8**, BLIP ViT-L 136.7, BLIP-base 131.4 | Different dataset/metric |
| 7 | `image-tiny-diffusion` | CIFAR-10 32×32 unconditional FID: **303.47** (512 generated vs 2,048 test images) | from-scratch 702k UNet | CIFAR-10 FID: EDM **1.97** uncond (1.79 cond), DDPM 3.17, StyleGAN2-ADA 2.42 cond | Different sample count/protocol |
| 8 | `router-distilbert-tiny` | Banking77 **full test set (3,080)**: **76.0%** accuracy, macro-F1 0.748; first-300 subset 78.7% | DistilBERT 66M, 2,464 class-balanced train rows | Banking77 full-data BERT **93.66%**, USE+ConveRT 93.36%, RoBERTa-Banking77 93.51% | Same benchmark, less training data |
| 9 | `embed-minilm-tiny` | STSBenchmark STS test (1,379 pairs): Spearman **0.818** | all-MiniLM-L6-v2 base: 0.820 | MTEB English v2 mean: Qwen3-Embedding-8B **75.22**, Gemini Embedding 73.30, NV-Embed-v2 69.81 | Related (single STS task vs MTEB aggregate) |
| 10 | `whisper-tiny-stt` | LibriSpeech test-clean test[:24] normalized WER: **3.35%** | openai/whisper-tiny base: 5.66% | LibriSpeech test-clean WER: Canary-1B-Flash **1.48%**, Parakeet TDT 0.6B v2 1.69%, Whisper large-v2 2.5% | Same corpus, subset/protocol differs |

## Per-model details and sources

### 1. Cyber — `cyber-defensive-tiny` (Qwen2.5-0.5B-Instruct + LoRA)

- **Our eval:** `tihanyin/CyberMetric`, `CyberMetric-80-v1.json` (80 multiple-choice questions, 4 options). We score the letter log-likelihood of A/B/C/D under a zero-shot defensive-cyber system prompt; adapter enabled vs `disable_adapter()` base.
- **Result:** **39/80 = 48.75%** (base **25/80 = 31.25%**), a +17.5 point improvement from 32 LoRA steps.
- **Top reference (CyberMetric paper v2, Table III, https://arxiv.org/abs/2402.07688):** GPT-4o 96.25%, GPT-4-turbo 96.25%, Mixtral-8x7B-Instruct 92.50%, GPT-3.5-turbo 90.00%, Gemini-pro 90.00%, Llama-3-8B-Instruct 81.25%; human mean 72%.
- **Caveat:** same 80-question benchmark, but the paper uses its own prompting protocol and much larger models; our 48.75% is a tiny-model result, not directly comparable to GPT-4o. The model is defensive-only and retains base refusal behavior (not abliterated).

### 2. Agentic — `agentic-qwen-tiny` (Qwen2.5-0.5B-Instruct + LoRA)

- **Our eval:** local held-out 12-prompt tool-use set authored for this benchmark (`AGENTIC_EVAL` in `suite/benchmark_all.py`): list_dir, read_file, grep, write_file, edit_file and run_shell variations. Greedy generation; parse `<tool_call>{...}</tool_call>`, then check tool name and exact arguments.
- **Result:** fine-tuned parse **91.7%**, tool-name **50.0%**, exact call **33.3%**; base 8.3% / 8.3% / 0.0%.
- **Top reference (Berkeley Function Calling Leaderboard V4, https://gorilla.cs.berkeley.edu/leaderboard.html, updated 2026-04-12):** Claude-Opus-4-5 77.47%, Claude-Sonnet-4-5 73.24%, Gemini-3-Pro-Preview 72.51%, GLM-4.6 72.38% overall accuracy.
- **Caveat:** BFCL is a large multi-turn/tool-calling benchmark with many functions and languages; our 12-prompt synthetic eval only checks basic single-call emission. The fine-tune learns the output format but tool/argument accuracy is far below frontier function-calling models.

### 3. Code — `code-qwen-tiny` (Qwen2.5-Coder-0.5B-Instruct + LoRA)

- **Our eval:** OpenAI HumanEval test split, held-out indices 64–75 (n=12; indices 0–63 were the 64 training examples). Prompt asks to complete the given function; greedy generation (`max_new_tokens=176`); generated program executed against the official unit tests in a subprocess with a 10 s timeout.
- **Result:** fine-tuned **0/12 = 0.0% pass@1**; base Qwen2.5-Coder-0.5B-Instruct **0/12** under the same prompt (the base model tends to spend the token budget explaining before its code block). The 32-step LoRA overfit the 64 training problems and did not transfer to held-out problems.
- **Top reference (HumanEval full-set pass@1):** Qwen2.5-Coder-32B-Instruct **92.7** (Qwen2.5-Coder report, https://arxiv.org/abs/2409.12186), Claude 3.5 Sonnet 92.0%, GPT-4o 90.2%, Llama 3.1 405B 89.0%, Qwen2.5-72B 86.6%, DeepSeek-V3 base 65.2.
- **Caveat:** different model size, subset (12 held-out problems vs 164), prompt, and decoding budget. This is the weakest of our 10 models relative to its base and is documented as a demo of the training pipeline rather than a useful coding model.

### 4. Math — `math-qwen-tiny` (Qwen2.5-0.5B-Instruct + LoRA)

- **Our eval:** GSM8K test split first 12 questions (`test[:12]`), greedy; exact match on the final numeric answer (gold = text after `####`).
- **Result:** fine-tuned **1/12 = 8.3%**; base Qwen2.5-0.5B-Instruct **1/12 = 8.3%**. On this tiny subset the 32-step LoRA did not improve over its base model.
- **Top reference (GSM8K):** Llama 3.1 405B Instruct 96.8 (8-shot majority), Claude 3.5 Sonnet 96.4% (0-shot CoT), Qwen2.5-72B-Instruct 95.8, DeepSeek-V3 base 89.3 (8-shot); sources: Meta Llama 3.1 model card, Anthropic Claude 3.5 Sonnet card, Qwen2.5 report, DeepSeek-V3 report.
- **Caveat:** 12-question subset vs full 1,319-question test set; 0.5B base vs frontier models; greedy no majority/self-consistency. The model card includes a hand-picked correct sample, but the measured held-out accuracy is only 8.3%.

### 5. Text-to-speech — `tts-speecht5-tiny` (SpeechT5 + HiFi-GAN)

- **Our eval:** 8 held-out LibriSpeech dummy utterances not used in TTS training. Generate speech with fine-tuned SpeechT5 (or base SpeechT5) + HiFi-GAN vocoder, then transcribe the generated audio with base `openai/whisper-tiny` greedy; normalized word error rate of transcription vs reference text.
- **Result:** fine-tuned round-trip WER **41.4%** (mean output 3.92 s) vs base SpeechT5 **19.4%** (mean 3.43 s). The 24-step demo fine-tune **degraded** intelligibility relative to base; listen to `reports/tts-speecht5-tiny-sample.wav` before use.
- **Top reference (different metrics):** SpeechT5 paper MOS 3.65 ± 0.04 on LibriTTS (https://arxiv.org/abs/2110.07205); VITS MOS 4.43 ± 0.06 on LJSpeech (https://arxiv.org/abs/2106.06103); StyleTTS 2 MOS 4.15 (https://arxiv.org/abs/2306.07691). TTS Arena V2 Elo snapshot: Aurora 1694, star-june 1627, MiniMax Speech 02 HD 1584, Inworld TTS 1.5 MAX 1583, Kokoro v1.0 1477 ± 22, StyleTTS2 1370 ± 55.
- **Caveat:** MOS/Elo are subjective human-preference metrics; our round-trip WER is an objective intelligibility proxy using a tiny ASR judge. Fine-tuned model is not production TTS.

### 6. Vision captioning — `vision-blip-tiny` (BLIP-base + LoRA)

- **Our eval:** synthetic shape/count/colour/background captioning generator; 30 held-out images with unseen random seeds 48–77 (training used seeds 0–47). Exact caption match plus component parsing for count/shape/colour/background; fine-tuned vs base BLIP.
- **Result:** exact match **33.3%** (base 0.0%); count **33.3%** (base 10.0%), shape **96.7%** (base 53.3%), colour **100%** (base 90.0%), background **100%** (base 46.7%).
- **Top reference (fine-tuned COCO Karpathy test CIDEr):** BLIP-2 ViT-g OPT-2.7B **145.8**, OFA 930M 145.3, BLIP ViT-L 136.7, BLIP-base 131.4 (BLIP paper https://arxiv.org/abs/2201.12086 Table 1; BLIP-2 https://arxiv.org/abs/2301.12597 Table 3).
- **Caveat:** top reference is COCO natural-image captioning CIDEr; our eval is synthetic controlled images with exact-match/component scoring, so it measures instruction-like counting/shape binding on a narrow domain, not open-domain caption quality. Counting remains the weak spot.

### 7. Image generation — `image-tiny-diffusion` (702,499-param UNet, from scratch)

- **Our eval:** DDIM 30 steps from the tiny UNet trained 3 epochs on 2,048 CIFAR-10 32×32 images. Generate 512 images and compare against 2,048 CIFAR-10 test images with Fréchet Inception Distance (torchmetrics `FrechetInceptionDistance(feature=2048, normalize=False)`, uint8 images).
- **Result:** **FID = 303.47** (691 s total eval s generation; 512 generated vs 2,048 real).
- **Top reference (CIFAR-10 FID, protocols differ):** EDM **1.97** unconditional (1.79 class-conditional), DDPM 3.17 unconditional, StyleGAN2-ADA 2.42 class-conditional.
- **Caveat:** our FID uses a small generated/reference sample size (512/2,048) and a 702k-param model trained on 2,048 images; published FIDs use 50,000 samples, class conditioning, different architectures/training budgets and often FID-vs-train-set. The result confirms this is an educational from-scratch diffusion demo with high FID, not a competitive generator.

### 8. Intent router — `router-distilbert-tiny` (DistilBERT, 66M)

- **Our eval:** `PolyAI/banking77` **full test set (3,080 utterances, 77 intents)**; accuracy and macro-F1. Training uses a class-balanced 2,464-example subset (32 examples per intent × 77 intents, all labels covered, 2 epochs, 154 CPU steps).
- **Result:** **76.0% accuracy** (2,341/3,080), **macro-F1 0.748**; first-300 subset 78.7%. (History: the first training run accidentally selected only 15 of 77 intents from the label-ordered dataset and scored 17.4% on the full test set while showing a misleading 93.0% on an 8-intent 300-example subset. The training script was fixed, the model retrained, and the old 93.0% claim was removed from the card/README.)
- **Top reference (Banking77 full train/test):** BERT fine-tuned on full training set **93.66%**, USE+ConveRT 93.36% (Casanueva et al. 2020, https://arxiv.org/abs/2003.04807 Table 5); community `philschmid/RoBERTa-Banking77` 93.51%, `philschmid/BERT-Banking77` 92.76%.
- **Caveat:** same benchmark and full test set, but top numbers use all ~10,000 training examples vs our 2,464-example subset with a 66M DistilBERT; the gap is expected. Fast and tiny for on-device routing.

### 9. Text embeddings — `embed-minilm-tiny` (all-MiniLM-L6-v2)

- **Our eval:** `mteb/stsbenchmark-sts` test split (1,379 sentence pairs); Spearman correlation of cosine similarity vs human similarity score; fine-tuned vs base all-MiniLM-L6-v2.
- **Result:** fine-tuned **Spearman 0.818** vs base **0.820** — the tiny NLI fine-tune slightly lowers STS-B versus the original MiniLM.
- **Top reference (MTEB):** MTEB English v2 mean task score: Qwen3-Embedding-8B **75.22** (STS 88.58), Gemini Embedding 73.30, NV-Embed-v2 69.81, OpenAI text-embedding-3-large 66.43 (English v2; 64.6 on older MTEB); base `all-MiniLM-L6-v2` 56.26 on the older 56-task MTEB (MTEB paper https://arxiv.org/abs/2210.07316; STS average 78.90).
- **Caveat:** top numbers are MTEB aggregate scores across many tasks, not STSBenchmark-only; our 0.818 is just the STS-B test split. Base MiniLM remains the better drop-in embedding; the fine-tuned adapter is a demonstration.

### 10. Speech-to-text — `whisper-tiny-stt` (Whisper-tiny, 39M)

- **Our eval:** `AudioLLMs/librispeech_test_clean`, test split first 24 utterances (`test[:24]`); audio decoded to 16 kHz, greedy generation; normalized WER (lowercase, strip punctuation) for fine-tuned fine-tune vs base `openai/whisper-tiny`.
- **Result:** fine-tuned **3.35%** normalized WER vs base whisper-tiny **5.66%** (n=24).
- **Top reference (LibriSpeech test-clean WER):** Canary-1B-Flash **1.48%**, Parakeet TDT 0.6B v2 **1.69%**, OpenAI Whisper large-v2 2.5% (beam + temperature fallback; 2.7% greedy). Whisper-tiny base is 7.54% on its HF card / 6.7% in the original paper. Open ASR Leaderboard.
- **Caveat:** same corpus (test-clean) but only a 24-utterance subset vs full 2,620 utterances, greedy decoding, and our own normalization; top models are 10–100× larger. Tiny whisper is suitable for on-device demos.

## Reproduction

```powershell
.\.venv\Scripts\python.exe -m suite.benchmark_all --tasks all
# or individual tasks, e.g.:
.\.venv\Scripts\python.exe -m suite.benchmark_all --tasks cyber,agentic,router,embed
```

Results are written incrementally to `reports/benchmarks.json`; raw samples are in `reports/*-benchmark-samples.json`. All local evaluations ran CPU-only on the laptop with no remote inference; top-model numbers are cited from the public sources linked in each section.

## Bottom line

- **Biggest gains vs base:** vision BLIP LoRA (exact caption 0% → 33.3%, shape 53% → 97%, background 47% → 100%), cyber LoRA (31.3% → 48.8% on CyberMetric-80), agentic format learning (parse 8% → 92%), Whisper fine-tune (WER 5.66% → 3.35% on test-clean test[:24], still far above large models' 1.5–2.5%).
- **No gain / regression on these small evals:** router retrained to 76.0% full-set (still far below full-data BERT 93.7%), embeddings unchanged-to-slightly-lower, code fine-tune 0/12 held-out, math fine-tune 1/12, TTS fine-tune WER worse than base, tiny diffusion FID far above published CIFAR-10 models.
- **Honest scope:** demo-scale laptop models, not frontier replacements. Use them as reproducible on-device building blocks and starter code; benchmark numbers are recorded in full in `reports/benchmarks.json`.
