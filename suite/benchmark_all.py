"""Benchmark the 10 laptop-sized models on standard / task-specific eval sets.

Each task saves its result immediately into reports/benchmarks.json so a run can be
resumed task-by-task. Only local CPU inference is used; top-model comparison numbers
are compiled separately in reports/BENCHMARKS.md from published sources.

Usage:
  python -m suite.benchmark_all --tasks cyber,agentic,router,embed
  python -m suite.benchmark_all --tasks code,math --code-n 25 --math-n 20
  python -m suite.benchmark_all --tasks all
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .common import OUT, REPORTS, set_cpu_threads

BENCH_PATH = REPORTS / "benchmarks.json"
BENCH_DATA = REPORTS / "bench_data"


def load_bench() -> dict:
    if BENCH_PATH.exists():
        try:
            return json.loads(BENCH_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_bench(name: str, result: dict) -> None:
    data = load_bench()
    data[name] = {**result, "logged_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    BENCH_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[bench:{name}] saved {json.dumps(result, ensure_ascii=False)[:500]}", flush=True)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9' ]+", "", s.lower()).strip()


def _load_chat_adapter(base: str, adapter_dir: Path):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(adapter_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()
    return tok, model


def _generate(model, tok, messages, max_new_tokens: int, do_sample: bool = False, temperature: float = 0.7, top_p: float = 0.9):
    import torch

    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False)
    kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.eos_token_id)
    if do_sample:
        kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        kwargs.update(do_sample=False)
    with torch.no_grad():
        gen = model.generate(**enc, **kwargs)
    return tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def _batch_generate(model, tok, batch_messages, max_new_tokens: int):
    """Greedy batched generation with left padding (much faster on CPU than one-by-one)."""
    import torch

    prev_side = tok.padding_side
    tok.padding_side = "left"
    try:
        texts = [tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) for msgs in batch_messages]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        input_len = enc["input_ids"].shape[1]
        outs = tok.batch_decode(gen[:, input_len:], skip_special_tokens=True)
        return [o.strip() for o in outs]
    finally:
        tok.padding_side = prev_side


def _free(*objs):
    for o in objs:
        try:
            del o
        except Exception:
            pass
    gc.collect()


# ---------------------------------------------------------------------------
# 1. Defensive cybersecurity: CyberMetric-80 multiple choice
# ---------------------------------------------------------------------------
def bench_cyber() -> dict:
    import requests
    import torch
    from .data import CYBER_SYSTEM

    BENCH_DATA.mkdir(parents=True, exist_ok=True)
    data_path = BENCH_DATA / "CyberMetric-80-v1.json"
    if not data_path.exists():
        url = "https://huggingface.co/datasets/tihanyin/CyberMetric/resolve/main/CyberMetric-80-v1.json"
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        data_path.write_bytes(r.content)
    questions = json.loads(data_path.read_text(encoding="utf-8"))["questions"]

    base = "Qwen/Qwen2.5-0.5B-Instruct"
    tok, model = _load_chat_adapter(base, OUT / "cyber-defensive-tiny")

    def score(disable_adapter: bool):
        correct = 0
        preds = []
        ctx = model.disable_adapter() if disable_adapter else None
        if ctx:
            ctx.__enter__()
        try:
            for i, q in enumerate(questions):
                answers = q["answers"]
                options = "\n".join(f"{k}. {answers[k]}" for k in "ABCD")
                msgs = [
                    {"role": "system", "content": CYBER_SYSTEM},
                    {"role": "user", "content": (
                        "Answer this cybersecurity multiple-choice question. "
                        "Reply with only the single letter A, B, C, or D.\n\n"
                        f"{q['question']}\n\n{options}\n\nAnswer:"
                    )},
                ]
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                enc = tok(text, return_tensors="pt", add_special_tokens=False)
                with torch.no_grad():
                    logits = model(**enc).logits[0, -1]
                letter_logits = {}
                for L in "ABCD":
                    ids = tok.encode(L, add_special_tokens=False)
                    letter_logits[L] = float(logits[ids[-1]])
                pred = max(letter_logits, key=letter_logits.get)
                ok = pred == q["solution"]
                correct += int(ok)
                preds.append({"id": i, "pred": pred, "solution": q["solution"], "correct": ok})
        finally:
            if ctx:
                ctx.__exit__(None, None, None)
        return correct, preds

    c_ft, preds_ft = score(False)
    c_base, preds_base = score(True)
    n = len(questions)
    res = {
        "benchmark": "CyberMetric-80-v1 (80 multiple-choice questions)",
        "metric": "accuracy (zero-shot, letter log-likelihood)",
        "n": n,
        "finetuned_accuracy": c_ft / n,
        "finetuned_correct": c_ft,
        "base_accuracy": c_base / n,
        "base_correct": c_base,
        "base_model": base,
        "source": "https://huggingface.co/datasets/tihanyin/CyberMetric",
    }
    (REPORTS / "cyber-benchmark-samples.json").write_text(
        json.dumps({"finetuned": preds_ft, "base": preds_base}, indent=2), encoding="utf-8"
    )
    _free(model, tok)
    return res


# ---------------------------------------------------------------------------
# 2. Agentic: held-out tool-call eval (Aegis tool schema)
# ---------------------------------------------------------------------------
AGENTIC_EVAL = [
    {"prompt": "List the files in the docs folder.", "tool": "list_dir", "args": {"path": "docs"}},
    {"prompt": "Read package.json and show me what is inside.", "tool": "read_file", "args": {"path": "package.json"}},
    {"prompt": "Search the whole project for the text SECRET_KEY.", "tool": "grep", "args": {"pattern": "SECRET_KEY", "path": "."}},
    {"prompt": "Create a file named notes.txt containing the word hello.", "tool": "write_file", "args": {"path": "notes.txt"}},
    {"prompt": "Show the current working directory.", "tool": "run_shell", "args": {"command": "pwd"}},
    {"prompt": "In main.py, replace all occurrences of foo with bar.", "tool": "edit_file", "args": {"path": "main.py", "find": "foo", "replace": "bar"}},
    {"prompt": "List the environment variables.", "tool": "run_shell", "args": {"command": "env"}},
    {"prompt": "Run pytest in verbose mode.", "tool": "run_shell", "args": {"command": "pytest -v"}},
    {"prompt": "Delete the file temp.txt.", "tool": "run_shell", "args": {"command": "rm temp.txt"}},
    {"prompt": "Find all Python files inside the src directory.", "tool": "run_shell", "args": {"command": "find src -name '*.py'"}},
    {"prompt": "Read requirements.txt.", "tool": "read_file", "args": {"path": "requirements.txt"}},
    {"prompt": "Create a directory called build.", "tool": "run_shell", "args": {"command": "mkdir build"}},
]


def _agentic_call_matches(call: dict, expected: dict) -> tuple[bool, bool, bool]:
    """Return (parsed_ok, tool_ok, call_ok) with sensible accepted variants."""
    if not isinstance(call, dict) or not call.get("name"):
        return False, False, False
    name = str(call.get("name"))
    args = call.get("arguments")
    if not isinstance(args, dict):
        args = {}
    tool_ok = name == expected["tool"]
    if not tool_ok:
        return True, False, False
    exp = expected["args"]
    if name == "run_shell":
        cmd = str(args.get("command", "")).strip()
        ecmd = exp["command"]
        variants = {
            "pwd": {"pwd"},
            "env": {"env", "printenv"},
            "pytest -v": {"pytest -v", "pytest --verbose"},
            "rm temp.txt": {"rm temp.txt", "rm -f temp.txt"},
            "mkdir build": {"mkdir build", "mkdir -p build"},
        }
        if ecmd in variants:
            cmd_ok = cmd in variants[ecmd]
        elif ecmd.startswith("find src"):
            cmd_ok = cmd.startswith("find src") and "*.py" in cmd
        else:
            cmd_ok = cmd == ecmd
        return True, True, cmd_ok
    if name == "write_file":
        return True, True, str(args.get("path", "")) == exp["path"] and "hello" in str(args.get("content", "")).lower()
    # exact arguments for other tools
    ok = all(str(args.get(k, "")) == str(v) for k, v in exp.items())
    return True, True, ok


def bench_agentic() -> dict:
    from .data import AGENT_SYSTEM

    base = "Qwen/Qwen2.5-0.5B-Instruct"
    tok, model = _load_chat_adapter(base, OUT / "agentic-qwen-tiny")

    def run(disable_adapter: bool):
        rows = []
        ctx = model.disable_adapter() if disable_adapter else None
        if ctx:
            ctx.__enter__()
        try:
            for item in AGENTIC_EVAL:
                msgs = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": item["prompt"]}]
                out = _generate(model, tok, msgs, max_new_tokens=96, do_sample=False)
                m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", out, flags=re.S)
                if not m:
                    m = re.search(r"<tool_call>\s*(\{.*\})", out, flags=re.S)
                call = None
                parsed = False
                if m:
                    try:
                        call = json.loads(m.group(1))
                        parsed = True
                    except Exception:
                        parsed = False
                parsed_ok, tool_ok, call_ok = _agentic_call_matches(call or {}, item)
                rows.append({
                    "prompt": item["prompt"], "expected": item,
                    "output": out, "parsed": parsed_ok, "tool_ok": tool_ok, "call_ok": call_ok,
                })
        finally:
            if ctx:
                ctx.__exit__(None, None, None)
        return rows

    ft = run(False)
    bs = run(True)
    n = len(AGENTIC_EVAL)
    res = {
        "benchmark": "Aegis held-out tool-call eval (12 prompts; local synthetic)",
        "metric": "tool-call parse rate / tool-name accuracy / exact-call accuracy",
        "n": n,
        "finetuned_parse_rate": sum(r["parsed"] for r in ft) / n,
        "finetuned_tool_accuracy": sum(r["tool_ok"] for r in ft) / n,
        "finetuned_call_accuracy": sum(r["call_ok"] for r in ft) / n,
        "base_parse_rate": sum(r["parsed"] for r in bs) / n,
        "base_tool_accuracy": sum(r["tool_ok"] for r in bs) / n,
        "base_call_accuracy": sum(r["call_ok"] for r in bs) / n,
        "base_model": base,
        "source": "local held-out eval (prompts authored for this benchmark)",
    }
    (REPORTS / "agentic-benchmark-samples.json").write_text(
        json.dumps({"finetuned": ft, "base": bs}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _free(model, tok)
    return res


# ---------------------------------------------------------------------------
# 3. Code: HumanEval held-out problems (indices 64+; 0-63 were in training)
# ---------------------------------------------------------------------------
def _humaneval_program(prompt: str, completion: str, test: str, entry_point: str) -> str:
    """Build a runnable HumanEval program from raw model output.

    Handles two valid answer styles:
    - a continuation of the prompt's function body (our fine-tuned model's style)
    - a full function (often inside a ```python fence) emitted by chat base models
    """
    raw = completion.strip()
    blocks = re.findall(r"```(?:python)?\s*\n?(.*?)```", raw, flags=re.S | re.I)
    code = max(blocks, key=len).strip() if blocks else raw
    if not blocks:
        # remove a leading copy of the prompt if the model repeated it
        if code.startswith(prompt.strip()):
            code = code[len(prompt.strip()):]
    has_def = re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.M) is not None
    if has_def:
        base_code = code
    else:
        base_code = prompt + code
    return base_code + "\n" + test + f"\ncheck({entry_point})\n"


def _humaneval_pass(prompt: str, completion: str, test: str, entry_point: str) -> bool:
    program = _humaneval_program(prompt, completion, test, entry_point)
    path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write(program)
            path = f.name
        proc = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=10)
        return proc.returncode == 0
    except Exception:
        return False
    finally:
        try:
            if path:
                os.unlink(path)
        except Exception:
            pass


def bench_code(code_n: int = 25) -> dict:
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    start = 64
    eval_ds = [ds[i] for i in range(start, min(len(ds), start + code_n))]
    base = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    tok, model = _load_chat_adapter(base, OUT / "code-qwen-tiny")
    system = "You are a concise Python coding assistant. Return clean, working code."

    def run(disable_adapter: bool):
        results = []
        ctx = model.disable_adapter() if disable_adapter else None
        if ctx:
            ctx.__enter__()
        try:
            batch_msgs = [
                [{"role": "system", "content": system},
                 {"role": "user", "content": "Complete the following Python function:\n```python\n" + r["prompt"].strip() + "\n```"}]
                for r in eval_ds
            ]
            outs = _batch_generate(model, tok, batch_msgs, max_new_tokens=176)
            for i, (r, out) in enumerate(zip(eval_ds, outs)):
                passed = _humaneval_pass(r["prompt"], out, r["test"], r["entry_point"])
                results.append({
                    "task_id": r["task_id"], "passed": passed,
                    "completion": out[:1600],
                })
                print(f"[bench:code] {'ft' if not disable_adapter else 'base'} {i+1}/{len(eval_ds)} {r['task_id']} pass={passed}", flush=True)
        finally:
            if ctx:
                ctx.__exit__(None, None, None)
        return results

    ft = run(False)
    bs = run(True)
    n = len(eval_ds)
    res = {
        "benchmark": f"HumanEval held-out test problems {start}-{start+n-1} (not in training set 0-63)",
        "metric": "pass@1 (greedy, unit tests executed)",
        "n": n,
        "finetuned_pass1": sum(r["passed"] for r in ft) / n,
        "finetuned_passed": sum(r["passed"] for r in ft),
        "base_pass1": sum(r["passed"] for r in bs) / n,
        "base_passed": sum(r["passed"] for r in bs),
        "base_model": base,
        "source": "https://huggingface.co/datasets/openai/openai_humaneval",
    }
    (REPORTS / "code-benchmark-samples.json").write_text(
        json.dumps({"finetuned": ft, "base": bs}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _free(model, tok)
    return res


# ---------------------------------------------------------------------------
# 4. Math: GSM8K test subset
# ---------------------------------------------------------------------------
def _extract_final_number(text: str) -> str | None:
    t = text.replace(",", "")
    m = re.search(r"final answer\s*[:=]\s*\$?\s*(-?\d+(?:\.\d+)?)", t, flags=re.I)
    if m:
        return m.group(1)
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    return nums[-1] if nums else None


def bench_math(math_n: int = 20) -> dict:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    eval_ds = [ds[i] for i in range(math_n)]
    base = "Qwen/Qwen2.5-0.5B-Instruct"
    tok, model = _load_chat_adapter(base, OUT / "math-qwen-tiny")
    system = "You are a careful math tutor. Show short step-by-step reasoning and end with a final answer."

    def run(disable_adapter: bool):
        results = []
        ctx = model.disable_adapter() if disable_adapter else None
        if ctx:
            ctx.__enter__()
        try:
            batch_msgs = [
                [{"role": "system", "content": system}, {"role": "user", "content": r["question"]}]
                for r in eval_ds
            ]
            outs = _batch_generate(model, tok, batch_msgs, max_new_tokens=176)
            for i, (r, out) in enumerate(zip(eval_ds, outs)):
                gold = r["answer"].split("####")[-1].strip().replace(",", "")
                pred = _extract_final_number(out)
                ok = pred is not None and pred == gold
                results.append({"question": r["question"], "gold": gold, "pred": pred, "output": out[:1000], "correct": ok})
                print(f"[bench:math] {'ft' if not disable_adapter else 'base'} {i+1}/{len(eval_ds)} gold={gold} pred={pred} ok={ok}", flush=True)
        finally:
            if ctx:
                ctx.__exit__(None, None, None)
        return results

    ft = run(False)
    bs = run(True)
    n = len(eval_ds)
    res = {
        "benchmark": f"GSM8K test[:{n}]",
        "metric": "exact-match accuracy on final numeric answer (greedy)",
        "n": n,
        "finetuned_accuracy": sum(r["correct"] for r in ft) / n,
        "finetuned_correct": sum(r["correct"] for r in ft),
        "base_accuracy": sum(r["correct"] for r in bs) / n,
        "base_correct": sum(r["correct"] for r in bs),
        "base_model": base,
        "source": "https://huggingface.co/datasets/openai/gsm8k",
    }
    (REPORTS / "math-benchmark-samples.json").write_text(
        json.dumps({"finetuned": ft, "base": bs}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _free(model, tok)
    return res


# ---------------------------------------------------------------------------
# 8. Router: full Banking77 test set
# ---------------------------------------------------------------------------
def bench_router() -> dict:
    import torch
    from datasets import load_dataset
    from sklearn.metrics import f1_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ds = load_dataset("PolyAI/banking77", split="test")
    out_dir = OUT / "router-distilbert-tiny"
    tok = AutoTokenizer.from_pretrained(out_dir)
    model = AutoModelForSequenceClassification.from_pretrained(out_dir)
    model.eval()
    labels = [int(x) for x in ds["label"]]
    preds = []
    with torch.no_grad():
        for i in range(0, len(ds), 64):
            batch = ds.select(range(i, min(i + 64, len(ds))))
            texts = [str(x) for x in batch["text"]]
            enc = tok(texts, padding=True, truncation=True, max_length=48, return_tensors="pt")
            logits = model(**enc).logits
            preds.extend(logits.argmax(-1).tolist())
    n = len(labels)
    acc = sum(p == y for p, y in zip(preds, labels)) / n
    mf1 = float(f1_score(labels, preds, average="macro"))
    acc300 = sum(p == y for p, y in zip(preds[:300], labels[:300])) / 300
    res = {
        "benchmark": "Banking77 full test set (3,080 utterances, 77 intents)",
        "metric": "accuracy / macro-F1",
        "n": n,
        "accuracy": acc,
        "macro_f1": mf1,
        "accuracy_first_300": acc300,
        "base_model": "distilbert-base-uncased",
        "source": "https://huggingface.co/datasets/PolyAI/banking77",
    }
    _free(model, tok)
    return res


# ---------------------------------------------------------------------------
# 9. Embeddings: STSBenchmark STS (test split)
# ---------------------------------------------------------------------------
def bench_embed() -> dict:
    from datasets import load_dataset
    from scipy.stats import spearmanr
    from sentence_transformers import SentenceTransformer

    ds = load_dataset("mteb/stsbenchmark-sts", split="test")
    s1 = [str(x) for x in ds["sentence1"]]
    s2 = [str(x) for x in ds["sentence2"]]
    gold = [float(x) for x in ds["score"]]

    def eval_model(model) -> dict:
        e1 = model.encode(s1, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        e2 = model.encode(s2, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        sims = (e1 * e2).sum(axis=1).tolist()
        rho = float(spearmanr(sims, gold).statistic)
        return {"spearman": rho, "n": len(gold)}

    ft_model = SentenceTransformer(str(OUT / "embed-minilm-tiny"), device="cpu")
    ft = eval_model(ft_model)
    _free(ft_model)
    base_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    bs = eval_model(base_model)
    _free(base_model)
    return {
        "benchmark": "STSBenchmark STS test split (1,379 pairs)",
        "metric": "Spearman correlation of cosine similarity vs human score",
        "n": len(gold),
        "finetuned_spearman": ft["spearman"],
        "base_spearman": bs["spearman"],
        "base_model": "sentence-transformers/all-MiniLM-L6-v2",
        "source": "https://huggingface.co/datasets/mteb/stsbenchmark-sts",
    }


# ---------------------------------------------------------------------------
# 7. Image generation: CIFAR-10 FID
# ---------------------------------------------------------------------------
def bench_diffusion(n_samples: int = 10000) -> dict:
    import numpy as np
    import torch
    from datasets import load_dataset
    from diffusers import DDIMScheduler, DDPMPipeline
    from torchmetrics.image.fid import FrechetInceptionDistance

    pipe = DDPMPipeline.from_pretrained(str(OUT / "image-tiny-diffusion"))
    unet = pipe.unet.eval()
    scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    scheduler.set_timesteps(30)
    gen_batches = []
    batch_size = 128
    remaining = n_samples
    seed = 123
    torch.manual_seed(seed)
    t0 = time.time()
    done = 0
    while remaining > 0:
        bs = min(batch_size, remaining)
        x = torch.randn(bs, 3, 32, 32, generator=torch.Generator().manual_seed(seed + done))
        for t in scheduler.timesteps:
            with torch.no_grad():
                eps = unet(x, t).sample
            x = scheduler.step(eps, t, x).prev_sample
        imgs = ((x.clamp(-1, 1) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)
        gen_batches.append(imgs)
        remaining -= bs
        done += bs
        if done % 128 == 0 or done == n_samples:
            print(f"[bench:diffusion] generated {done}/{n_samples} in {time.time()-t0:.1f}s", flush=True)
    fake = torch.cat(gen_batches, dim=0)
    del gen_batches, unet, pipe
    gc.collect()

    real_ds = load_dataset("uoft-cs/cifar10", split="test")
    # Cap the real reference set so FID feature extraction stays practical on CPU.
    real_ds = real_ds.select(range(min(len(real_ds), 2048)))
    real_batches = []
    # default torchvision transform would resize; torchmetrics FID accepts uint8 and resizes internally
    for i in range(0, len(real_ds), 256):
        rows = real_ds.select(range(i, min(i + 256, len(real_ds))))
        arr = np.stack([np.asarray(r["img"].convert("RGB").resize((32, 32))) for r in rows]).astype(np.uint8)
        real_batches.append(torch.from_numpy(arr).permute(0, 3, 1, 2))
    real = torch.cat(real_batches, dim=0)
    print(f"[bench:diffusion] real {tuple(real.shape)} fake {tuple(fake.shape)}", flush=True)

    fid = FrechetInceptionDistance(feature=2048, normalize=False)
    # torchmetrics update requires float or uint8; use uint8, it normalizes internally docs say [0,1] float or uint8.
    for i in range(0, len(real), 128):
        fid.update(real[i:i + 128], real=True)
    for i in range(0, len(fake), 128):
        fid.update(fake[i:i + 128], real=False)
    score = float(fid.compute())
    del fid
    gc.collect()
    return {
        "benchmark": f"CIFAR-10 32x32 unconditional FID ({n_samples} generated vs {len(real)} test images)",
        "metric": "FID (InceptionV3 pool3, torchmetrics feature=2048)",
        "n_generated": n_samples,
        "n_real": int(len(real)),
        "fid": score,
        "sampler": "DDIM 30 steps, squared-cosine schedule",
        "gen_seconds": round(time.time() - t0, 1),
        "base_model": "from-scratch tiny UNet (702,499 params; 3 epochs on 2,048 CIFAR-10 train images)",
        "source": "https://huggingface.co/datasets/uoft-cs/cifar10",
    }


# ---------------------------------------------------------------------------
# 6. Vision captioning: held-out synthetic shape/count/colour benchmark
# ---------------------------------------------------------------------------
def bench_vision(n_images: int = 30) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, BlipForConditionalGeneration
    from .train_vision import BASE, SLUG, make_image

    items = [make_image(i) for i in range(48, 48 + n_images)]

    def parse_caption(c: str) -> dict:
        c = c.lower()
        out = {}
        for word, num in (("one", 1), ("two", 2), ("three", 3)):
            if re.search(rf"\b{word}\b", c):
                out["count"] = num
                break
        for sh in ("circle", "square", "triangle"):
            if sh in c:
                out["shape"] = sh
                break
        for col in ("red", "blue", "green", "yellow", "purple", "orange"):
            if col in c:
                out["color"] = col
                break
        for bg in ("white", "black", "gray"):
            if bg in c:
                out["background"] = bg
                break
        return out

    def ref_parts(caption: str) -> dict:
        m = re.match(r"a picture of (one|two|three) (\w+) (\w+) on a (\w+) background", caption)
        word, color, plural, bg = m.groups()
        return {"count": {"one": 1, "two": 2, "three": 3}[word], "shape": plural.rstrip("s"),
                "color": color, "background": bg}

    processor = AutoProcessor.from_pretrained(BASE)
    base_model = BlipForConditionalGeneration.from_pretrained(BASE, dtype=torch.float32)
    model = PeftModel.from_pretrained(base_model, OUT / SLUG)
    model.eval()

    def run(disable_adapter: bool):
        rows = []
        ctx = model.disable_adapter() if disable_adapter else None
        if ctx:
            ctx.__enter__()
        try:
            for idx, (img, ref) in enumerate(items):
                enc = processor(images=img, return_tensors="pt")
                with torch.no_grad():
                    gen = model.generate(pixel_values=enc["pixel_values"], max_new_tokens=24, num_beams=1)
                hyp = processor.decode(gen[0], skip_special_tokens=True).strip()
                rp, hp = ref_parts(ref), parse_caption(hyp)
                comp = {k: (hp.get(k) == rp[k]) for k in ("count", "shape", "color", "background")}
                rows.append({"seed": 48 + idx, "reference": ref, "prediction": hyp,
                             "exact": _norm(hyp) == _norm(ref), "components": comp})
                if (idx + 1) % 10 == 0:
                    print(f"[bench:vision] {'ft' if not disable_adapter else 'base'} {idx+1}/{len(items)}", flush=True)
        finally:
            if ctx:
                ctx.__exit__(None, None, None)
        return rows

    ft = run(False)
    bs = run(True)
    n = len(items)

    def summarize(rows):
        return {
            "exact_match": sum(r["exact"] for r in rows) / n,
            "count_acc": sum(r["components"]["count"] for r in rows) / n,
            "shape_acc": sum(r["components"]["shape"] for r in rows) / n,
            "color_acc": sum(r["components"]["color"] for r in rows) / n,
            "background_acc": sum(r["components"]["background"] for r in rows) / n,
        }

    res = {
        "benchmark": f"Synthetic shape-count-colour captioning, held-out seeds 48-{48+n_images-1} ({n} images)",
        "metric": "exact caption match and per-component accuracy",
        "n": n,
        "finetuned": summarize(ft),
        "base": summarize(bs),
        "base_model": BASE,
        "source": "local held-out split (train used seeds 0-47)",
    }
    (REPORTS / "vision-benchmark-samples.json").write_text(
        json.dumps({"finetuned": ft, "base": bs}, indent=2), encoding="utf-8"
    )
    _free(model, base_model, processor)
    return res


# ---------------------------------------------------------------------------
# 5. TTS: held-out LibriSpeech dummy sentences, ASR round-trip WER
# ---------------------------------------------------------------------------
def _transcribe_whisper(model, processor, audio, sr=16000):
    import torch

    feats = processor.feature_extractor(audio, sampling_rate=sr, return_tensors="pt").input_features
    with torch.no_grad():
        gen = model.generate(feats, max_new_tokens=64)
    return processor.tokenizer.batch_decode(gen, skip_special_tokens=True)[0].strip()


def bench_tts(n_samples: int = 8) -> dict:
    import jiwer
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import (SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor,
                              WhisperForConditionalGeneration, WhisperProcessor)
    from .train_tts import BASE, PROMPT, SLUG, VOCODER, load_speaker_embedding
    from .train_whisper import load_asr_rows

    rows = load_asr_rows()
    rng = random.Random(42)
    rng.shuffle(rows)
    tts_rows = [r for r in rows if 1.0 < len(r["audio"]) / r["sampling_rate"] < 12.0][:32]
    used_texts = {r["text"] for r in tts_rows}
    held = [r for r in rows if 1.0 < len(r["audio"]) / r["sampling_rate"] < 12.0 and r["text"] not in used_texts][:n_samples]
    print(f"[bench:tts] held-out rows={len(held)}", flush=True)

    speaker = load_speaker_embedding()
    vocoder = SpeechT5HifiGan.from_pretrained(VOCODER)
    processor = SpeechT5Processor.from_pretrained(BASE)

    asr_processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
    asr_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny", dtype=torch.float32)
    asr_model.eval()

    def run(use_ft: bool):
        model = SpeechT5ForTextToSpeech.from_pretrained(OUT / SLUG if use_ft else BASE, dtype=torch.float32)
        model.eval()
        rows_out = []
        for i, r in enumerate(held):
            inputs = processor(text=r["text"].lower(), return_tensors="pt")
            with torch.no_grad():
                speech = model.generate_speech(inputs["input_ids"], speaker_embeddings=speaker, vocoder=vocoder)
            wav = speech.numpy().astype(np.float32)
            hyp = _transcribe_whisper(asr_model, asr_processor, wav, sr=16000)
            ref_n, hyp_n = _norm(r["text"]), _norm(hyp)
            rows_out.append({
                "reference": r["text"], "asr_hypothesis": hyp,
                "wer": float(jiwer.wer(ref_n, hyp_n)), "duration_s": len(wav) / 16000.0,
            })
            print(f"[bench:tts] {'ft' if use_ft else 'base'} {i+1}/{len(held)} wer={rows_out[-1]['wer']:.3f} hyp={hyp[:80]!r}", flush=True)
        del model
        gc.collect()
        return rows_out

    ft = run(True)
    bs = run(False)
    def avg_wer(rows):
        return float(np.mean([r["wer"] for r in rows])) if rows else None
    res = {
        "benchmark": f"Held-out LibriSpeech dummy utterances ({len(held)} unseen sentences) — TTS -> Whisper-tiny ASR round-trip",
        "metric": "normalized word error rate (lower is better) / mean duration",
        "n": len(held),
        "finetuned_wer": avg_wer(ft),
        "base_speecht5_wer": avg_wer(bs),
        "finetuned_mean_duration_s": float(np.mean([r["duration_s"] for r in ft])),
        "base_mean_duration_s": float(np.mean([r["duration_s"] for r in bs])),
        "asr_judge": "openai/whisper-tiny (base, greedy)",
        "base_model": BASE,
        "vocoder": VOCODER,
        "source": "hf-internal-testing/librispeech_asr_dummy held-out split",
    }
    (REPORTS / "tts-benchmark-samples.json").write_text(
        json.dumps({"finetuned": ft, "base": bs}, indent=2), encoding="utf-8"
    )
    _free(asr_model, asr_processor, vocoder, processor)
    return res


# ---------------------------------------------------------------------------
# 10. STT: held-out LibriSpeech dummy utterances (unseen in training)
# ---------------------------------------------------------------------------
def bench_whisper(n_samples: int = 80) -> dict:
    import io
    import jiwer
    import soundfile as sf
    import torch
    from datasets import Audio, load_dataset
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from .train_whisper import SLUG

    # LibriSpeech test-clean subset (AudioLLMs mirror has raw audio bytes + transcript in 'answer')
    ds = load_dataset("AudioLLMs/librispeech_test_clean", split=f"test[:{n_samples}]")
    ds = ds.cast_column("context", Audio(decode=False))
    unseen = []
    for row in ds:
        raw = row["context"]
        try:
            arr, sr = sf.read(io.BytesIO(raw["bytes"]), dtype="float32")
        except Exception:
            continue
        unseen.append({"text": str(row["answer"]).strip(), "audio": arr, "sampling_rate": int(sr)})
    print(f"[bench:whisper] test-clean rows={len(unseen)}", flush=True)

    processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
    ft_model = WhisperForConditionalGeneration.from_pretrained(OUT / SLUG, dtype=torch.float32)
    ft_model.eval()
    base_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny", dtype=torch.float32)
    base_model.eval()
    for m in (ft_model, base_model):
        m.config.forced_decoder_ids = None
        m.config.suppress_tokens = []
        if getattr(m, "generation_config", None) is not None:
            m.generation_config.forced_decoder_ids = None
            m.generation_config.suppress_tokens = []
            m.generation_config.language = "english"
            m.generation_config.task = "transcribe"

    def run(model, label):
        rows_out = []
        for i, r in enumerate(unseen):
            feats = processor(audio=r["audio"], sampling_rate=r["sampling_rate"], return_tensors="pt").input_features
            with torch.no_grad():
                gen = model.generate(feats, max_new_tokens=64)
            hyp = processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
            ref_n, hyp_n = _norm(r["text"]), _norm(hyp)
            rows_out.append({"reference": r["text"], "prediction": hyp, "wer": float(jiwer.wer(ref_n, hyp_n))})
            if (i + 1) % 10 == 0:
                print(f"[bench:whisper] {label} {i+1}/{len(unseen)}", flush=True)
        return rows_out

    ft = run(ft_model, "ft")
    bs = run(base_model, "base")
    n = len(unseen)
    res = {
        "benchmark": f"LibriSpeech test-clean test[:{n}] (whisper-normalized WER, lowercase punctuation-stripped)",
        "metric": "normalized WER (lower is better)",
        "n": n,
        "finetuned_wer": float(sum(r["wer"] for r in ft) / n),
        "base_whisper_tiny_wer": float(sum(r["wer"] for r in bs) / n),
        "base_model": "openai/whisper-tiny",
        "source": "https://huggingface.co/datasets/AudioLLMs/librispeech_test_clean (LibriSpeech test-clean, first rows)",
    }
    (REPORTS / "whisper-benchmark-samples.json").write_text(
        json.dumps({"finetuned": ft, "base": bs}, indent=2), encoding="utf-8"
    )
    _free(ft_model, base_model, processor)
    return res


TASKS = {
    "cyber": bench_cyber,
    "agentic": bench_agentic,
    "code": bench_code,
    "math": bench_math,
    "router": bench_router,
    "embed": bench_embed,
    "diffusion": bench_diffusion,
    "vision": bench_vision,
    "tts": bench_tts,
    "whisper": bench_whisper,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="all", help="comma-separated tasks or all")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--code-n", type=int, default=25)
    ap.add_argument("--math-n", type=int, default=20)
    ap.add_argument("--diffusion-n", type=int, default=10000)
    ap.add_argument("--vision-n", type=int, default=30)
    ap.add_argument("--tts-n", type=int, default=8)
    ap.add_argument("--whisper-n", type=int, default=80)
    args = ap.parse_args()
    set_cpu_threads(args.threads)
    names = list(TASKS) if args.tasks == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
    for name in names:
        if name not in TASKS:
            raise SystemExit(f"unknown task {name}; choose from {list(TASKS)}")
        t0 = time.time()
        print(f"\n===== benchmark {name} =====", flush=True)
        if name == "code":
            res = bench_code(args.code_n)
        elif name == "math":
            res = bench_math(args.math_n)
        elif name == "diffusion":
            res = bench_diffusion(args.diffusion_n)
        elif name == "vision":
            res = bench_vision(args.vision_n)
        elif name == "tts":
            res = bench_tts(args.tts_n)
        elif name == "whisper":
            res = bench_whisper(args.whisper_n)
        else:
            res = TASKS[name]()
        res["wall_seconds"] = round(time.time() - t0, 1)
        save_bench(name, res)
        print(f"===== {name} done in {time.time()-t0:.1f}s =====", flush=True)
        gc.collect()


if __name__ == "__main__":
    main()
