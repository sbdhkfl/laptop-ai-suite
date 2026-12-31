"""Fine-tune a BLIP vision-language captioner with LoRA on a synthetic visual-reasoning set (CPU)."""
from __future__ import annotations

import json
import math
import random
import time

from .common import OUT, REPORTS, log_metrics, seed_everything, set_cpu_threads

BASE = "Salesforce/blip-image-captioning-base"
SLUG = "vision-blip-tiny"

COLORS = {"red": (220, 40, 40), "blue": (40, 90, 220), "green": (40, 170, 70), "yellow": (240, 210, 40),
          "purple": (150, 60, 200), "orange": (240, 140, 30)}
SHAPES = ["circle", "square", "triangle"]
BGS = {"white": (255, 255, 255), "black": (20, 20, 20), "gray": (180, 180, 180)}


def make_image(seed: int):
    from PIL import Image, ImageDraw
    rng = random.Random(seed)
    shape = rng.choice(SHAPES)
    color_name = rng.choice(list(COLORS))
    bg_name = rng.choice(list(BGS))
    count = rng.choice([1, 2, 3])
    img = Image.new("RGB", (256, 256), BGS[bg_name])
    d = ImageDraw.Draw(img)
    for i in range(count):
        cx = 64 + i * (128 // max(1, count)) + rng.randint(-10, 10)
        cy = 128 + rng.randint(-30, 30)
        r = 30
        if shape == "circle":
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=COLORS[color_name])
        elif shape == "square":
            d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=COLORS[color_name])
        else:
            d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=COLORS[color_name])
    word = {1: "one", 2: "two", 3: "three"}[count]
    plural = shape if count == 1 else shape + "s"
    caption = f"a picture of {word} {color_name} {plural} on a {bg_name} background"
    return img, caption


def main() -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, BlipForConditionalGeneration

    seed_everything(42)
    set_cpu_threads(10)
    out_dir = OUT / SLUG
    out_dir.mkdir(parents=True, exist_ok=True)

    items = [make_image(i) for i in range(48)]
    random.Random(42).shuffle(items)
    eval_items = items[:4]
    train_items = items[4:]

    processor = AutoProcessor.from_pretrained(BASE)
    model = BlipForConditionalGeneration.from_pretrained(BASE, dtype=torch.float32)
    lora = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
                      target_modules=["query", "key", "value"])
    model = get_peft_model(model, lora)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[{SLUG}] trainable={sum(p.numel() for p in trainable):,}")
    model.train()
    opt = torch.optim.AdamW(trainable, lr=5e-4, weight_decay=0.01)
    steps = 24
    batch_size = 2
    t0 = time.time()
    losses = []
    for step in range(steps):
        batch = [train_items[(step * batch_size + j) % len(train_items)] for j in range(batch_size)]
        imgs = [b[0] for b in batch]
        texts = [b[1] for b in batch]
        enc = processor(images=imgs, text=texts, return_tensors="pt", padding=True, truncation=True, max_length=32)
        labels = enc["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        opt.zero_grad(set_to_none=True)
        out = model(pixel_values=enc["pixel_values"], input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"], labels=labels)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses.append(float(out.loss.detach()))
        if step % 4 == 0 or step == steps - 1:
            print(f"[{SLUG}] step {step+1}/{steps} loss={losses[-1]:.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    # generate captions
    model.eval()
    samples = []
    with torch.no_grad():
        for img, ref in eval_items:
            enc = processor(images=img, return_tensors="pt")
            gen = model.generate(pixel_values=enc["pixel_values"], max_new_tokens=24, num_beams=1)
            hyp = processor.decode(gen[0], skip_special_tokens=True).strip()
            samples.append({"reference": ref, "prediction": hyp})
            print(f"[{SLUG}] ref={ref!r} hyp={hyp!r}")
    for i, (img, ref) in enumerate(eval_items):
        img.save(out_dir / f"eval-{i}.png")
    (REPORTS / f"{SLUG}-samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    metrics = {"base_model": BASE, "slug": SLUG, "dataset": "synthetic shape-count-color captions (48 images)",
               "train_rows": len(train_items), "steps": steps, "batch_size": batch_size,
               "final_loss": losses[-1], "train_seconds": round(time.time() - t0, 1)}
    log_metrics(SLUG, metrics)
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
