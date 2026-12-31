"""CPU-friendly LoRA SFT for the small chat models.

Usage:
  python -m suite.train_sft --task cyber --steps 30
  python -m suite.train_sft --task agentic --steps 30
  python -m suite.train_sft --task code --steps 30
  python -m suite.train_sft --task math --steps 30
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .common import MODEL_REPOS, OUT, REPORTS, log_metrics, seed_everything, set_cpu_threads, write_jsonl
from .data import build_agentic_examples, build_cyber_examples

TASKS = {
    "cyber": {
        "base": "Qwen/Qwen2.5-0.5B-Instruct",
        "slug": "cyber-defensive-tiny",
        "max_len": 384,
        "lr": 3e-4,
        "steps": 32,
        "prompts": [
            "A user reports a suspicious login alert from another country. What are the first defensive steps?",
            "How should I harden an internet-facing Linux server?",
        ],
    },
    "agentic": {
        "base": "Qwen/Qwen2.5-0.5B-Instruct",
        "slug": "agentic-qwen-tiny",
        "max_len": 448,
        "lr": 5e-4,
        "steps": 32,
        "prompts": [
            "List the files in this project and tell me what the README says.",
            "Find every TODO comment in the codebase and summarize where they are.",
        ],
    },
    "code": {
        "base": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "slug": "code-qwen-tiny",
        "max_len": 384,
        "lr": 3e-4,
        "steps": 32,
        "prompts": [
            "Write a Python function that returns the sum of the squares of the first n positive integers.\n```python\ndef sum_squares(n: int) -> int:\n```",
            "Write a Python function that merges two sorted lists into one sorted list.",
        ],
    },
    "math": {
        "base": "Qwen/Qwen2.5-0.5B-Instruct",
        "slug": "math-qwen-tiny",
        "max_len": 384,
        "lr": 3e-4,
        "steps": 32,
        "prompts": [
            "A store sells pencils in packs of 6. If Maya buys 4 packs and gives 5 pencils away, how many pencils does she have?",
            "Solve for x: 3x + 7 = 28.",
        ],
    },
}


def load_task_rows(task: str) -> list[dict]:
    if task == "cyber":
        return build_cyber_examples()
    if task == "agentic":
        return build_agentic_examples()
    if task == "code":
        from datasets import load_dataset
        ds = load_dataset("openai/openai_humaneval", split="test[:64]")
        rows = []
        for r in ds:
            solution = (r.get("canonical_solution") or "").strip()
            rows.append({
                "task": "code",
                "messages": [
                    {"role": "system", "content": "You are a concise Python coding assistant. Return clean, working code."},
                    {"role": "user", "content": "Complete the following Python function:\n```python\n" + r["prompt"].strip() + "\n```"},
                    {"role": "assistant", "content": solution},
                ],
            })
        return rows
    if task == "math":
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="train[:64]")
        rows = []
        for r in ds:
            ans = r["answer"].replace("####", "\nFinal answer:")
            rows.append({
                "task": "math",
                "messages": [
                    {"role": "system", "content": "You are a careful math tutor. Show short step-by-step reasoning and end with a final answer."},
                    {"role": "user", "content": r["question"]},
                    {"role": "assistant", "content": ans},
                ],
            })
        return rows
    raise ValueError(task)


def encode_chat(tokenizer, messages: list[dict], max_len: int):
    """Tokenize a chat and supervise ALL assistant turns (tool calls + final answers).

    Non-assistant turns (system/user/tool responses) are masked with -100. This matters for
    multi-turn agentic trajectories where the earlier assistant turns contain <tool_call>.
    """
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    full = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=max_len)
    input_ids = full["input_ids"]
    labels = [-100] * len(input_ids)
    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        try:
            start_text = tokenizer.apply_chat_template(messages[:i], tokenize=False, add_generation_prompt=True)
            end_text = tokenizer.apply_chat_template(messages[:i + 1], tokenize=False, add_generation_prompt=False)
            s_ids = tokenizer(start_text, add_special_tokens=False)["input_ids"]
            e_ids = tokenizer(end_text, add_special_tokens=False)["input_ids"]
            if e_ids[:len(s_ids)] != s_ids:
                continue
            start, end = len(s_ids), min(len(e_ids), len(input_ids))
            for j in range(start, end):
                labels[j] = input_ids[j]
        except Exception:
            continue
    return input_ids, labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--skip-generate", action="store_true")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = TASKS[args.task]
    steps = args.steps or cfg["steps"]
    lr = args.lr or cfg["lr"]
    slug = cfg["slug"]
    seed_everything(42)
    set_cpu_threads(args.threads)
    out_dir = OUT / slug
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_task_rows(args.task)
    write_jsonl(OUT / f"{slug}-train.jsonl", rows)
    print(f"[{slug}] rows={len(rows)} base={cfg['base']} steps={steps} lr={lr}")

    tokenizer = AutoTokenizer.from_pretrained(cfg["base"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg["base"], dtype=torch.float32)
    model.config.use_cache = False
    lora = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"[{slug}] trainable params={n_train:,}")
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    losses: list[float] = []
    t0 = time.time()
    order = list(range(len(rows)))
    import random
    rng = random.Random(42)
    rng.shuffle(order)
    for step in range(steps):
        row = rows[order[step % len(order)]]
        input_ids, labels = encode_chat(tokenizer, row["messages"], cfg["max_len"])
        x = torch.tensor([input_ids], dtype=torch.long)
        y = torch.tensor([labels], dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=x, labels=y)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if step % 4 == 0 or step == steps - 1:
            print(f"[{slug}] step {step+1}/{steps} loss={losses[-1]:.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"[{slug}] saved adapter to {out_dir} in {time.time()-t0:.1f}s")

    samples = []
    if not args.skip_generate:
        from .data import AGENT_SYSTEM, CYBER_SYSTEM
        model.eval()
        for prompt in cfg["prompts"]:
            if args.task == "agentic":
                msgs = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": prompt}]
            elif args.task == "cyber":
                msgs = [{"role": "system", "content": CYBER_SYSTEM}, {"role": "user", "content": prompt}]
            else:
                msgs = [{"role": "user", "content": prompt}]
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id)
            answer = tokenizer.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            samples.append({"prompt": prompt, "response": answer})
            print(f"[{slug}] sample for {prompt[:50]!r}: {answer[:160]!r}")
        (REPORTS / f"{slug}-samples.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")

    metrics = {
        "task": args.task,
        "base_model": cfg["base"],
        "slug": slug,
        "steps": steps,
        "lr": lr,
        "lora_rank": args.rank,
        "trainable_params": n_train,
        "final_loss": losses[-1],
        "mean_last_8_loss": sum(losses[-8:]) / max(1, len(losses[-8:])),
        "train_seconds": round(time.time() - t0, 1),
        "train_rows": len(rows),
    }
    log_metrics(slug, metrics)
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
