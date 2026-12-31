---
license: mit
library_name: transformers
pipeline_tag: text-to-speech
base_model: microsoft/speecht5_tts
tags:
  - text-to-speech
  - speecht5
  - tts
  - cpu-friendly
  - tiny
---

# TTS SpeechT5 Tiny

**Laptop text-to-speech fine-tune (SpeechT5 + HiFi-GAN)**

Part of the [Laptop AI Suite](https://github.com/sbdhkfl/laptop-ai-suite): 10 tiny models built on an Intel i7-1260P ultrabook with 16 GB RAM and no CUDA GPU.

## Model details

- **Base model / approach:** `microsoft/speecht5_tts`
- **Task:** Laptop text-to-speech fine-tune (SpeechT5 + HiFi-GAN)
- **Repo:** `sbdhkfl/tts-speecht5-tiny`

## Training metrics

- **base_model**: microsoft/speecht5_tts
- **vocoder**: microsoft/speecht5_hifigan
- **dataset**: hf-internal-testing/librispeech_asr_dummy + Matthijs/cmu-arctic-xvectors (jmk x-vector)
- **train_rows**: 32
- **steps**: 24
- **final_loss**: 0.9008
- **sample_seconds**: 7.26
- **train_seconds**: 230.4

## Benchmark comparison

- **Held-out LibriSpeech-dummy TTS -> Whisper-tiny ASR round-trip WER (8 sentences):** **41.4%** vs base SpeechT5 19.4% (lower is better; the 24-step demo fine-tune is worse than base).
- **Top-model reference:** MOS on LibriTTS/LJSpeech — SpeechT5 paper 3.65, VITS 4.43, StyleTTS 2 4.15; TTS Arena V2 Elo top (Aurora) 1694, Kokoro v1.0 1477. Different subjective/objective metric; listen before use.
- [Full benchmark comparison](https://github.com/sbdhkfl/laptop-ai-suite/blob/master/reports/BENCHMARKS.md)

## Usage

```python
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
```

## Notes & limitations

- Fine-tuned on 32 LibriSpeech dummy clips with a CMU ARCTIC speaker embedding.
- Demo-scale: 24 CPU steps; voice quality is limited and should be evaluated on your own text.

## Evaluation samples

```json
{
  "prompt": "Hello from the tiny laptop text to speech model. I run on a CPU and fit in low memory.",
  "duration_s": 7.264
}
```


## Reproducibility

Training code, data generators, metrics, and evaluation samples live at https://github.com/sbdhkfl/laptop-ai-suite.
