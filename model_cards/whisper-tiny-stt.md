---
license: mit
library_name: transformers
pipeline_tag: automatic-speech-recognition
base_model: openai/whisper-tiny
tags:
  - speech-to-text
  - whisper
  - asr
  - tiny
  - cpu-friendly
---

# Whisper Tiny STT

**Laptop speech-to-text fine-tune (Whisper-tiny)**

Part of the [Laptop AI Suite](https://github.com/sbdhkfl/laptop-ai-suite): 10 tiny models built on an Intel i7-1260P ultrabook with 16 GB RAM and no CUDA GPU.

## Model details

- **Base model / approach:** `openai/whisper-tiny`
- **Task:** Laptop speech-to-text fine-tune (Whisper-tiny)
- **Repo:** `sbdhkfl/whisper-tiny-stt`

## Training metrics

- **base_model**: openai/whisper-tiny
- **dataset**: hf-internal-testing/librispeech_asr_dummy
- **train_rows**: 65
- **eval_rows**: 4
- **steps**: 28
- **final_loss**: 3.043
- **eval_wer**: 0.04762
- **train_seconds**: 199
- **eval_wer_note**: case/punctuation-normalized

## Benchmark comparison

- **LibriSpeech test-clean test[:24] normalized WER:** **3.3%** vs base openai/whisper-tiny 5.7% (lower is better).
- **Top-model reference:** LibriSpeech test-clean WER — Canary-1B-Flash 1.48%, Parakeet TDT 0.6B v2 1.69%, Whisper large-v2 2.5% (beam+fallback), whisper-tiny base 7.54% on HF card; normalization/decoding differs.
- [Full benchmark comparison](https://github.com/sbdhkfl/laptop-ai-suite/blob/master/reports/BENCHMARKS.md)

## Usage

```python
import soundfile as sf
from transformers import WhisperProcessor, WhisperForConditionalGeneration
p = WhisperProcessor.from_pretrained("sbdhkfl/whisper-tiny-stt")
m = WhisperForConditionalGeneration.from_pretrained("sbdhkfl/whisper-tiny-stt")
audio, sr = sf.read("speech.wav")
feats = p(audio=audio, sampling_rate=sr, return_tensors="pt").input_features
print(p.batch_decode(m.generate(feats), skip_special_tokens=True)[0])
```

## Notes & limitations

- Full fine-tune of Whisper-tiny on the public LibriSpeech dummy split (28 CPU steps).
- English short utterances; evaluate WER on your own audio.

## Evaluation samples

```json
[
  {
    "reference": "THE OTHER VOICE SNAPPED WITH A HARSH URGENCY CLEARLY USED TO COMMAND",
    "prediction": "The other voice snapped with a harsh urgency clearly used to command"
  },
  {
    "reference": "THE LITTLE GIRL HAD BEEN ASLEEP BUT SHE HEARD THE RAPS AND OPENED THE DOOR",
    "prediction": "The little girl had been asleep, but she heard the wraps and opened the door."
  },
  {
    "reference": "THERE WAS SILENCE THEN AND STILL WONDERING BRION WAS ONCE MORE ASLEEP",
    "prediction": "There was silence then, and still wondering, Brienne was once more asleep"
  },
  {
    "reference": "WHERE IS THAT",
    "prediction": "Where is that?"
  }
]
```


## Reproducibility

Training code, data generators, metrics, and evaluation samples live at https://github.com/sbdhkfl/laptop-ai-suite.
