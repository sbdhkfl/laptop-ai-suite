"""Fine-tune a tiny BERT intent router on Banking77 (CPU-friendly)."""
from __future__ import annotations

import argparse
import json
import random
import time

from .common import OUT, REPORTS, log_metrics, seed_everything, set_cpu_threads

BASE = "distilbert-base-uncased"
SLUG = "router-distilbert-tiny"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--per-class", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=0, help="0 = full epochs")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    import torch
    from datasets import load_dataset
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    seed_everything(42)
    set_cpu_threads(args.threads)
    out_dir = OUT / SLUG
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("PolyAI/banking77")
    label_names = ds["train"].features["label"].names
    # Banking77 is ordered by label, so select[:1800] only covers 15 of 77 intents!
    # Build a class-balanced subset that covers every one of the 77 intents.
    rng = random.Random(42)
    by_label: dict[int, list[int]] = {}
    for i, lab in enumerate(ds["train"]["label"]):
        by_label.setdefault(int(lab), []).append(i)
    selected: list[int] = []
    per_class = args.per_class
    for lab in sorted(by_label):
        idxs = by_label[lab][:]
        rng.shuffle(idxs)
        selected.extend(idxs[:per_class])
    rng.shuffle(selected)
    train = ds["train"].select(selected)
    test = ds["test"]  # full 3,080-example test set
    print("train", len(train), "test", len(test), "labels", len(label_names),
          "covered", len({int(x) for x in train["label"]}))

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
    max_steps = args.max_steps
    for epoch in range(args.epochs):
        for input_ids, attention_mask, labels in train_loader:
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(out.loss.detach()))
            steps += 1
            if steps % 10 == 0 or steps == 1:
                print(f"[{SLUG}] epoch {epoch+1} step {steps} loss={losses[-1]:.3f} elapsed={time.time()-t0:.1f}s", flush=True)
            if max_steps and steps >= max_steps:
                break
        if max_steps and steps >= max_steps:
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
               "per_class": per_class, "epochs": args.epochs,
               "label_coverage": len({int(x) for x in train["label"]}),
               "eval_accuracy": acc, "final_loss": losses[-1], "train_seconds": round(time.time() - t0, 1)}
    log_metrics(SLUG, metrics)
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (REPORTS / f"{SLUG}-samples.json").write_text(json.dumps(preds, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
