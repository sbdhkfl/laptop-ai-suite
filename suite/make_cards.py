"""Generate Hugging Face model cards from the recorded metrics and samples."""
from __future__ import annotations

import json
from pathlib import Path

from .common import MODEL_REPOS, OUT, REPORTS

META = {
    "cyber": {
        "slug": "cyber-defensive-tiny", "title": "Cyber Defensive Tiny",
        "tagline": "Laptop-sized defensive cybersecurity assistant (Qwen2.5-0.5B + LoRA)",
        "pipeline_tag": "text-generation", "library_name": "peft", "license": "apache-2.0",
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "tags": ["cybersecurity", "defensive-security", "lora", "peft", "tiny", "cpu-friendly"],
        "usage": """```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
model = AutoPeftModelForCausalLM.from_pretrained("sbdhkfl/cyber-defensive-tiny")
tok = AutoTokenizer.from_pretrained("sbdhkfl/cyber-defensive-tiny")
msgs = [{"role": "system", "content": "You are a defensive cybersecurity assistant."},
        {"role": "user", "content": "How do I triage a suspicious login alert?"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
print(tok.decode(model.generate(ids, max_new_tokens=160)[0][ids.shape[1]:], skip_special_tokens=True))
```""",
        "notes": [
            "Trained only for **defensive** security: hardening, detection, incident response, secure coding, recovery.",
            "Intentionally **not abliterated**: the adapter keeps refusal behaviour for offensive misuse.",
            "Demo-scale: 33 curated defensive Q&A examples, 32 CPU LoRA steps. Not a production security oracle.",
        ],
    },
    "agentic": {
        "slug": "agentic-qwen-tiny", "title": "Agentic Qwen Tiny",
        "tagline": "Tiny tool-use agent fine-tuned exclusively on agentic trajectories",
        "pipeline_tag": "text-generation", "library_name": "peft", "license": "apache-2.0",
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "tags": ["agent", "tool-use", "function-calling", "lora", "peft", "tiny", "cpu-friendly"],
        "usage": """```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
model = AutoPeftModelForCausalLM.from_pretrained("sbdhkfl/agentic-qwen-tiny")
tok = AutoTokenizer.from_pretrained("sbdhkfl/agentic-qwen-tiny")
# Use the tool-call format documented in this card:
# <tool_call>{"name": "...", "arguments": {...}}</tool_call>
```""",
        "notes": [
            "Trained **only** on synthetic agentic tool-use trajectories (list/read/write/edit/grep/shell tools, error recovery, multi-step tasks).",
            "Expected output format: `<tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>`; tool output is fed back inside `<tool_response>...</tool_response>`.",
            "Demo-scale: 40 synthetic trajectories, 32 CPU LoRA steps (all assistant turns, including `<tool_call>` turns, are supervised). The adapter is a behaviour primer, not a complete agent runtime.",
        ],
    },
    "code": {
        "slug": "code-qwen-tiny", "title": "Code Qwen Tiny",
        "tagline": "Tiny Python coding model (Qwen2.5-Coder-0.5B + LoRA)",
        "pipeline_tag": "text-generation", "library_name": "peft", "license": "apache-2.0",
        "base_model": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "tags": ["code", "python", "lora", "peft", "tiny", "cpu-friendly"],
        "usage": """```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
model = AutoPeftModelForCausalLM.from_pretrained("sbdhkfl/code-qwen-tiny")
tok = AutoTokenizer.from_pretrained("sbdhkfl/code-qwen-tiny")
msgs = [{"role": "user", "content": "Write a Python function that reverses a string."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
print(tok.decode(model.generate(ids, max_new_tokens=128)[0][ids.shape[1]:], skip_special_tokens=True))
```""",
        "notes": ["Fine-tuned on 64 HumanEval prompt/solution pairs.", "Demo-scale: 32 CPU LoRA steps; good for short functions, not multi-file reasoning."],
    },
    "math": {
        "slug": "math-qwen-tiny", "title": "Math Qwen Tiny",
        "tagline": "Tiny step-by-step math reasoner (Qwen2.5-0.5B + LoRA)",
        "pipeline_tag": "text-generation", "library_name": "peft", "license": "apache-2.0",
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "tags": ["math", "reasoning", "lora", "peft", "tiny", "cpu-friendly"],
        "usage": """```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
model = AutoPeftModelForCausalLM.from_pretrained("sbdhkfl/math-qwen-tiny")
tok = AutoTokenizer.from_pretrained("sbdhkfl/math-qwen-tiny")
msgs = [{"role": "user", "content": "Solve for x: 3x + 7 = 28."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
print(tok.decode(model.generate(ids, max_new_tokens=160)[0][ids.shape[1]:], skip_special_tokens=True))
```""",
        "notes": ["Fine-tuned on 64 GSM8K solutions.", "Demo-scale: 32 CPU LoRA steps; verify arithmetic on anything important."],
    },
    "tts": {
        "slug": "tts-speecht5-tiny", "title": "TTS SpeechT5 Tiny",
        "tagline": "Laptop text-to-speech fine-tune (SpeechT5 + HiFi-GAN)",
        "pipeline_tag": "text-to-speech", "library_name": "transformers", "license": "mit",
        "base_model": "microsoft/speecht5_tts",
        "tags": ["text-to-speech", "speecht5", "tts", "cpu-friendly", "tiny"],
        "usage": """```python
import io, zipfile, numpy as np, torch, soundfile as sf
from huggingface_hub import hf_hub_download
from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan
p = SpeechT5Processor.from_pretrained("sbdhkfl/tts-speecht5-tiny")
m = SpeechT5ForTextToSpeech.from_pretrained("sbdhkfl/tts-speecht5-tiny")
v = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan")
zp = hf_hub_download("Matthijs/cmu-arctic-xvectors", "spkrec-xvect.zip", repo_type="dataset")
with zipfile.ZipFile(zp) as z:
    spk = torch.tensor(np.load(io.BytesIO(z.read("spkrec-xvect/cmu_us_jmk_arctic-wav-arctic_a0219.npy")))).unsqueeze(0)
ids = p(text="Hello from my laptop.", return_tensors="pt")["input_ids"]
sf.write("out.wav", m.generate_speech(ids, spk, vocoder=v).numpy(), 16000)
```""",
        "notes": ["Fine-tuned on 32 LibriSpeech dummy clips with a CMU ARCTIC speaker embedding.", "Demo-scale: 24 CPU steps; voice quality is limited and should be evaluated on your own text."],
    },
    "vision": {
        "slug": "vision-blip-tiny", "title": "Vision BLIP Tiny",
        "tagline": "Laptop-sized image captioner (BLIP base + LoRA)",
        "pipeline_tag": "image-to-text", "library_name": "peft", "license": "bsd-3-clause",
        "base_model": "Salesforce/blip-image-captioning-base",
        "tags": ["vision", "image-captioning", "blip", "lora", "peft", "tiny", "cpu-friendly"],
        "usage": """```python
from PIL import Image
from peft import PeftModel
from transformers import AutoProcessor, BlipForConditionalGeneration
p = AutoProcessor.from_pretrained("sbdhkfl/vision-blip-tiny")
base = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
model = PeftModel.from_pretrained(base, "sbdhkfl/vision-blip-tiny")
img = Image.open("image.png").convert("RGB")
enc = p(images=img, return_tensors="pt")
print(p.decode(model.generate(pixel_values=enc["pixel_values"], max_new_tokens=24)[0], skip_special_tokens=True))
```""",
        "notes": ["LoRA fine-tune of BLIP base on 44 synthetic shape/count/colour images.", "Retains general BLIP captioning ability while adapting to the synthetic visual-reasoning set; demo-scale."],
    },
    "diffusion": {
        "slug": "image-tiny-diffusion", "title": "Image Tiny Diffusion",
        "tagline": "From-scratch 32×32 diffusion model that trains and runs on CPU",
        "pipeline_tag": "text-to-image", "library_name": "diffusers", "license": "mit",
        "base_model": "from-scratch tiny UNet",
        "tags": ["diffusion", "image-generation", "ddpm", "ddim", "tiny", "cpu-friendly", "from-scratch"],
        "usage": """```python
from diffusers import DDPMPipeline
pipe = DDPMPipeline.from_pretrained("sbdhkfl/image-tiny-diffusion")
img = pipe(num_inference_steps=30).images[0]
img.save("sample.png")
```""",
        "notes": ["A real from-scratch diffusion model (tiny UNet) trained on 2,048 CIFAR-10 32×32 images.", "Outputs are 32×32 low-resolution samples; this is a CPU-feasible educational image generator, not a photorealistic model."],
    },
    "router": {
        "slug": "router-distilbert-tiny", "title": "Router DistilBERT Tiny",
        "tagline": "Fast intent router (DistilBERT on Banking77)",
        "pipeline_tag": "text-classification", "library_name": "transformers", "license": "apache-2.0",
        "base_model": "distilbert/distilbert-base-uncased",
        "tags": ["router", "intent-classification", "distilbert", "tiny", "cpu-friendly"],
        "usage": """```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
tok = AutoTokenizer.from_pretrained("sbdhkfl/router-distilbert-tiny")
model = AutoModelForSequenceClassification.from_pretrained("sbdhkfl/router-distilbert-tiny")
enc = tok("I want to block my card", return_tensors="pt")
print(model(**enc).logits.argmax(-1), model.config.id2label)
```""",
        "notes": ["Fine-tuned on 1,800 Banking77 utterances for 77 banking intents.", "Useful as a fast task/intent router; accuracy is reported on a 300-example test subset."],
    },
    "embed": {
        "slug": "embed-minilm-tiny", "title": "Embed MiniLM Tiny",
        "tagline": "Laptop embedding model fine-tuned for semantic search",
        "pipeline_tag": "sentence-similarity", "library_name": "sentence-transformers", "license": "apache-2.0",
        "base_model": "sentence-transformers/all-MiniLM-L6-v2",
        "tags": ["embeddings", "sentence-transformers", "semantic-search", "tiny", "cpu-friendly"],
        "usage": """```python
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("sbdhkfl/embed-minilm-tiny")
v = m.encode(["reset my password", "I forgot my login"], normalize_embeddings=True)
print(float(v[0] @ v[1]))
```""",
        "notes": ["Fine-tuned with MultipleNegativesRankingLoss on 2,500 entailment pairs from all-NLI.", "Tiny (~90 MB) and fast on CPU; evaluate on your own retrieval domain."],
    },
    "whisper": {
        "slug": "whisper-tiny-stt", "title": "Whisper Tiny STT",
        "tagline": "Laptop speech-to-text fine-tune (Whisper-tiny)",
        "pipeline_tag": "automatic-speech-recognition", "library_name": "transformers", "license": "mit",
        "base_model": "openai/whisper-tiny",
        "tags": ["speech-to-text", "whisper", "asr", "tiny", "cpu-friendly"],
        "usage": """```python
import soundfile as sf
from transformers import WhisperProcessor, WhisperForConditionalGeneration
p = WhisperProcessor.from_pretrained("sbdhkfl/whisper-tiny-stt")
m = WhisperForConditionalGeneration.from_pretrained("sbdhkfl/whisper-tiny-stt")
audio, sr = sf.read("speech.wav")
feats = p(audio=audio, sampling_rate=sr, return_tensors="pt").input_features
print(p.batch_decode(m.generate(feats), skip_special_tokens=True)[0])
```""",
        "notes": ["Full fine-tune of Whisper-tiny on the public LibriSpeech dummy split (28 CPU steps).", "English short utterances; evaluate WER on your own audio."],
    },
}


def fmt_metrics(metrics: dict) -> str:
    lines = []
    for k, v in metrics.items():
        if k in ("logged_at", "task", "slug"):
            continue
        if isinstance(v, float):
            lines.append(f"- **{k}**: {v:.4g}")
        else:
            lines.append(f"- **{k}**: {v}")
    return "\n".join(lines)


def main() -> None:
    metrics = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8")) if (REPORTS / "metrics.json").exists() else {}
    for key, meta in META.items():
        slug = meta["slug"]
        m = metrics.get(slug, {})
        out_dir = OUT / slug
        out_dir.mkdir(parents=True, exist_ok=True)
        samples_path = REPORTS / f"{slug}-samples.json"
        samples_txt = ""
        if samples_path.exists():
            raw = samples_path.read_text(encoding="utf-8")
            if len(raw) > 6000:
                raw = raw[:6000] + "\n... (truncated)"
            samples_txt = "\n## Evaluation samples\n\n```json\n" + raw.strip() + "\n```\n"
        notes = "\n".join(f"- {n}" for n in meta["notes"])
        fm = [
            "---",
            f"license: {meta['license']}",
            f"library_name: {meta['library_name']}",
            f"pipeline_tag: {meta['pipeline_tag']}",
        ]
        if "/" in meta["base_model"] and " " not in meta["base_model"]:
            fm.append(f"base_model: {meta['base_model']}")
        fm += [
            "tags:",
            *[f"  - {t}" for t in meta["tags"]],
            "---",
            "",
        ]
        body = [
            f"# {meta['title']}",
            "",
            f"**{meta['tagline']}**",
            "",
            "Part of the [Laptop AI Suite](https://github.com/sbdhkfl/laptop-ai-suite): 10 tiny models built on an Intel i7-1260P ultrabook with 16 GB RAM and no CUDA GPU.",
            "",
            "## Model details",
            "",
            f"- **Base model / approach:** `{meta['base_model']}`",
            f"- **Task:** {meta['tagline']}",
            f"- **Repo:** `{MODEL_REPOS[key]}`",
            "",
            "## Training metrics",
            "",
            fmt_metrics(m) if m else "- metrics unavailable",
            "",
            "## Usage",
            "",
            meta["usage"],
            "",
            "## Notes & limitations",
            "",
            notes,
            samples_txt,
            "",
            "## Reproducibility",
            "",
            "Training code, data generators, metrics, and evaluation samples live at https://github.com/sbdhkfl/laptop-ai-suite.",
            "",
        ]
        card_text = "\n".join(fm + body)
        (out_dir / "README.md").write_text(card_text, encoding="utf-8")
        cards_dir = Path(__file__).resolve().parent.parent / "model_cards"
        cards_dir.mkdir(exist_ok=True)
        (cards_dir / f"{slug}.md").write_text(card_text, encoding="utf-8")
        print("wrote", out_dir / "README.md", "and model_cards/" + slug + ".md")


if __name__ == "__main__":
    main()
