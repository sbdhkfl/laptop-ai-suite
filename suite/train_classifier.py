"""Fine-tune a tiny BERT intent router on Banking77 (CPU-friendly)."""
from __future__ import annotations

import json
import random
import time

from .common import OUT, REPORTS, log_metrics, seed_everything, set_cpu_threads

BASE = "distilbert-base-uncased"
SLUG = "router-distilbert-tiny"


def main() -> None:
    import torch
    from datasets import load_dataset
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    seed_everything(42)
    set_cpu_threads(8)
    out_dir = OUT / SLUG
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("PolyAI/banking77")
    train = ds["train"].select(range(min(1800, len(ds["train"]))))
    test = ds["test"].select(range(min(300, len(ds["test"]))))
    label_names = train.features["label"].names
    print("train", len(train), "test", len(test), "labels", len(label_names))

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=len(label_names), id2label={i: n for i, n in enumerate(label_names)},
        label2id={n: i for i, n in enumerate(label_names)},
    )
    model.train()

    def collate(batch):
        texts = [b["text"] for b in batch]
        enc = tok(texts, padding=True, truncation=True, max_length=48, return_tensors="pt")
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return enc["input_ids"], enc["attention_mask"], labels

    train_loader = DataLoader(train, batch_size=32, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=0.01)
    t0 = time.time()
    steps = 0
    losses = []
    max_steps = 90
    for epoch in range(3):
        for input_ids, attention_mask, labels in train_loader:
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(out.loss.detach()))
            steps += 1
            if steps % 10 == 0 or steps == 1:
                print(f"[{SLUG}] step {steps} loss={losses[-1]:.3f} elapsed={time.time()-t0:.1f}s", flush=True)
            if steps >= max_steps:
                break
        if steps >= max_steps:
            break

    # eval
    model.eval()
    correct = 0
    total = 0
    preds = []
    with torch.no_grad():
        for i in range(0, len(test), 32):
            batch = [test[j] for j in range(i, min(i + 32, len(test)))]
            input_ids, attention_mask, labels = collate(batch)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            p = logits.argmax(-1)
            correct += int((p == labels).sum())
            total += len(labels)
            if len(preds) < 5:
                for j in range(len(p)):
                    preds.append({"text": batch[j]["text"], "expected": label_names[int(labels[j])],
                                  "predicted": label_names[int(p[j])]})
    acc = correct / max(1, total)
    print(f"[{SLUG}] accuracy={acc:.3f} ({correct}/{total}) in {time.time()-t0:.1f}s")
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    metrics = {"base_model": BASE, "slug": SLUG, "dataset": "PolyAI/banking77",
               "train_rows": len(train), "eval_rows": len(test), "steps": steps,
               "eval_accuracy": acc, "final_loss": losses[-1], "train_seconds": round(time.time() - t0, 1)}
    log_metrics(SLUG, metrics)
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (REPORTS / f"{SLUG}-samples.json").write_text(json.dumps(preds, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
