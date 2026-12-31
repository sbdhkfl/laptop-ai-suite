"""Fine-tune SpeechT5 (TTS) on the public LibriSpeech dummy set, CPU-friendly."""
from __future__ import annotations

import io
import json
import random
import time
import zipfile

from .common import OUT, REPORTS, log_metrics, seed_everything, set_cpu_threads
from .train_whisper import load_asr_rows

BASE = "microsoft/speecht5_tts"
VOCODER = "microsoft/speecht5_hifigan"
SLUG = "tts-speecht5-tiny"
PROMPT = "Hello from the tiny laptop text to speech model. I run on a CPU and fit in low memory."
XSPEAKER = "spkrec-xvect/cmu_us_jmk_arctic-wav-arctic_a0219.npy"


def load_speaker_embedding():
    """Load one 512-d CMU ARCTIC x-vector without relying on the legacy dataset script."""
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download

    zp = hf_hub_download("Matthijs/cmu-arctic-xvectors", "spkrec-xvect.zip", repo_type="dataset")
    with zipfile.ZipFile(zp) as z:
        arr = np.load(io.BytesIO(z.read(XSPEAKER)))
    return torch.tensor(arr, dtype=torch.float32).unsqueeze(0)


def main() -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor

    seed_everything(42)
    set_cpu_threads(8)
    out_dir = OUT / SLUG
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_asr_rows()
    rng = random.Random(42)
    rng.shuffle(rows)
    rows = [r for r in rows if 1.0 < len(r["audio"]) / r["sampling_rate"] < 12.0][:32]
    print("tts rows", len(rows))

    processor = SpeechT5Processor.from_pretrained(BASE)
    if processor.tokenizer.pad_token is None and processor.tokenizer.eos_token is not None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    model = SpeechT5ForTextToSpeech.from_pretrained(BASE, dtype=torch.float32)
    # speaker embedding from a CMU ARCTIC x-vector archive entry (speaker jmk)
    speaker_embeddings = load_speaker_embedding()

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    steps = 24
    t0 = time.time()
    losses = []
    for step in range(steps):
        row = rows[step % len(rows)]
        # SpeechT5 TTS: text is the encoder input, audio_target produces mel-spectrogram labels.
        batch = processor(text=row["text"], audio_target=row["audio"], sampling_rate=row["sampling_rate"],
                          return_tensors="pt")
        labels = batch["labels"]
        # SpeechT5's postnet reduces frames by reduction_factor, so crop to an even frame count (and cap length).
        rf = int(getattr(model.config, "reduction_factor", 2))
        frames = min(labels.shape[1], 256)
        frames -= frames % rf
        labels = labels[:, :frames, :].contiguous()
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    labels=labels, speaker_embeddings=speaker_embeddings)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(out.loss.detach()))
        if step % 4 == 0 or step == steps - 1:
            print(f"[{SLUG}] step {step+1}/{steps} loss={losses[-1]:.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    # synthesise a sample
    model.eval()
    inputs = processor(text=PROMPT, return_tensors="pt")
    vocoder = SpeechT5HifiGan.from_pretrained(VOCODER)
    with torch.no_grad():
        speech = model.generate_speech(inputs["input_ids"], speaker_embeddings=speaker_embeddings, vocoder=vocoder)
    wav = speech.numpy().astype(np.float32)
    sf.write(out_dir / "sample.wav", wav, samplerate=16000)
    sf.write(REPORTS / f"{SLUG}-sample.wav", wav, samplerate=16000)
    dur = len(wav) / 16000.0
    print(f"[{SLUG}] sample seconds={dur:.2f} peak={float(np.abs(wav).max()):.3f}")

    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    metrics = {"base_model": BASE, "vocoder": VOCODER, "slug": SLUG,
               "dataset": "hf-internal-testing/librispeech_asr_dummy + Matthijs/cmu-arctic-xvectors (jmk x-vector)",
               "train_rows": len(rows), "steps": steps, "final_loss": losses[-1],
               "sample_seconds": round(dur, 2), "train_seconds": round(time.time() - t0, 1)}
    log_metrics(SLUG, metrics)
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (REPORTS / f"{SLUG}-samples.json").write_text(json.dumps({"prompt": PROMPT, "duration_s": dur}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
