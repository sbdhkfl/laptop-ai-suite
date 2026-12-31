"""Fine-tune a tiny sentence embedding model on NLI entailment pairs (CPU)."""
from __future__ import annotations

import json
import random
import time

from .common import OUT, REPORTS, log_metrics, seed_everything, set_cpu_threads

BASE = "sentence-transformers/all-MiniLM-L6-v2"
SLUG = "embed-minilm-tiny"


def main() -> None:
    import numpy as np
    import torch
    from datasets import load_dataset
    from sentence_transformers import InputExample, SentenceTransformer, losses, models
    from torch.utils.data import DataLoader

    seed_everything(42)
    set_cpu_threads(8)
    out_dir = OUT / SLUG
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("sentence-transformers/all-nli", "pair", split="train[:2500]")
    cols = set(ds.features)
    examples = []
    for row in ds:
        if "anchor" in cols and "positive" in cols:
            a, b = str(row["anchor"]).strip(), str(row["positive"]).strip()
            ok = bool(a and b)
        else:
            a, b = str(row["premise"]).strip(), str(row["hypothesis"]).strip()
            ok = int(row.get("label", 0)) == 0 and bool(a and b)
        if ok:
            examples.append(InputExample(texts=[a, b]))
    print("positive pairs", len(examples))
    rng = random.Random(42)
    rng.shuffle(examples)

    model = SentenceTransformer(BASE, device="cpu")
    train_loader = DataLoader(examples, shuffle=True, batch_size=32, collate_fn=model.smart_batching_collate)
    loss_fn = losses.MultipleNegativesRankingLoss(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    model.train()
    t0 = time.time()
    losses_seen = []
    max_steps = 60
    step = 0
    for _epoch in range(2):
        for features, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            raw = loss_fn(features, labels)
            loss = raw["loss"] if isinstance(raw, dict) else raw
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses_seen.append(float(loss.detach()))
            step += 1
            if step % 10 == 0 or step == 1:
                print(f"[{SLUG}] step {step} loss={losses_seen[-1]:.4f} elapsed={time.time()-t0:.1f}s", flush=True)
            if step >= max_steps:
                break
        if step >= max_steps:
            break

    model.save(str(out_dir))
    # evaluation: cosine similarity on a small hand-written set
    queries = ["reset my password", "my card was stolen", "transfer money to a friend", "what is the exchange rate"]
    passages = ["I forgot my login credentials", "I need to block my credit card", "send funds to another person", "currency conversion rate"]
    q_emb = model.encode(queries, normalize_embeddings=True)
    p_emb = model.encode(passages, normalize_embeddings=True)
    sims = q_emb @ p_emb.T
    top1 = [int(np.argmax(row)) for row in sims]
    demo = [{"query": q, "best_passage": passages[i], "score": float(sims[j, i])} for j, (q, i) in enumerate(zip(queries, top1))]
    print("demo top1", top1)
    top1_acc = float(np.mean([i == j for j, i in enumerate(top1)]))
    metrics = {"base_model": BASE, "slug": SLUG, "dataset": "sentence-transformers/all-nli (pair, anchor/positive)",
               "train_pairs": len(examples), "steps": step, "final_loss": losses_seen[-1],
               "eval_top1": top1, "eval_top1_accuracy": top1_acc, "train_seconds": round(time.time() - t0, 1)}
    log_metrics(SLUG, metrics)
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (REPORTS / f"{SLUG}-samples.json").write_text(json.dumps(demo, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
