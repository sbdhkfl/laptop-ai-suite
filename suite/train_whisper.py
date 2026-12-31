"""Fine-tune Whisper tiny for speech-to-text on the public LibriSpeech dummy set (CPU)."""
from __future__ import annotations

import io
import json
import random
import time

from .common import OUT, REPORTS, log_metrics, seed_everything, set_cpu_threads

BASE = "openai/whisper-tiny"
SLUG = "whisper-tiny-stt"


def load_asr_rows():
    """Load the small librispeech dummy dataset and decode audio with soundfile if needed."""
    import soundfile as sf
    from datasets import Audio, load_dataset

    ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
    # Avoid datasets' torchcodec audio backend: keep raw bytes and decode with soundfile.
    ds = ds.cast_column("audio", Audio(decode=False))
    rows = []
    for row in ds:
        raw = row["audio"]
        if isinstance(raw, dict) and raw.get("bytes") is not None:
            arr, sr = sf.read(io.BytesIO(raw["bytes"]), dtype="float32")
        else:
            path = raw["path"] if isinstance(raw, dict) else str(raw)
            arr, sr = sf.read(path, dtype="float32")
        rows.append({"text": str(row["text"]).strip(), "audio": arr, "sampling_rate": int(sr)})
    return rows


def main() -> None:
    import jiwer
    import numpy as np
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    seed_everything(42)
    set_cpu_threads(8)
    out_dir = OUT / SLUG
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_asr_rows()
    print("rows", len(rows))
    rng = random.Random(42)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    eval_rows = [rows[i] for i in idx[:4]]
    train_rows = [rows[i] for i in idx[4:]]
    train_rows = [r for r in train_rows if len(r["audio"]) / r["sampling_rate"] < 14.0]

    processor = WhisperProcessor.from_pretrained(BASE)
    model = WhisperForConditionalGeneration.from_pretrained(BASE, dtype=torch.float32)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.forced_decoder_ids = None
        model.generation_config.suppress_tokens = []
        model.generation_config.language = "english"
        model.generation_config.task = "transcribe"
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-5, weight_decay=0.01)
    steps = 28
    t0 = time.time()
    losses = []
    for step in range(steps):
        row = train_rows[step % len(train_rows)]
        feats = processor.feature_extractor(row["audio"], sampling_rate=row["sampling_rate"],
                                            return_tensors="pt").input_features
        labels = processor.tokenizer(row["text"], return_tensors="pt", truncation=True,
                                     max_length=64).input_ids
        opt.zero_grad(set_to_none=True)
        out = model(input_features=feats, labels=labels)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(out.loss.detach()))
        if step % 4 == 0 or step == steps - 1:
            print(f"[{SLUG}] step {step+1}/{steps} loss={losses[-1]:.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    # evaluate
    model.eval()
    samples = []
    refs, hyps = [], []
    with torch.no_grad():
        for row in eval_rows:
            feats = processor(audio=row["audio"], sampling_rate=row["sampling_rate"], return_tensors="pt").input_features
            gen = model.generate(feats, max_new_tokens=48)
            hyp = processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
            ref = row["text"].strip()
            refs.append(ref)
            hyps.append(hyp)
            samples.append({"reference": ref, "prediction": hyp})
            print(f"[{SLUG}] ref={ref!r} hyp={hyp!r}")
    # LibriSpeech references are uppercase without punctuation, so normalise both sides for WER.
    import re

    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9' ]+", "", s.lower()).strip()

    wer = float(jiwer.wer([_norm(r) for r in refs], [_norm(h) for h in hyps])) if refs else 1.0
    print(f"[{SLUG}] WER={wer:.3f} in {time.time()-t0:.1f}s")

    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    metrics = {"base_model": BASE, "slug": SLUG, "dataset": "hf-internal-testing/librispeech_asr_dummy",
               "train_rows": len(train_rows), "eval_rows": len(eval_rows), "steps": steps,
               "final_loss": losses[-1], "eval_wer": wer, "train_seconds": round(time.time() - t0, 1)}
    log_metrics(SLUG, metrics)
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (REPORTS / f"{SLUG}-samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
