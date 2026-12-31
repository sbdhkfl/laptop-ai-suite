"""Shared helpers for the laptop-sized model suite."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
REPORTS = ROOT / "reports"

MODEL_REPOS = {
    "cyber": "sbdhkfl/cyber-defensive-tiny",
    "agentic": "sbdhkfl/agentic-qwen-tiny",
    "code": "sbdhkfl/code-qwen-tiny",
    "math": "sbdhkfl/math-qwen-tiny",
    "tts": "sbdhkfl/tts-speecht5-tiny",
    "vision": "sbdhkfl/vision-smolvlm-tiny",
    "diffusion": "sbdhkfl/image-tiny-diffusion",
    "router": "sbdhkfl/router-distilbert-tiny",
    "embed": "sbdhkfl/embed-minilm-tiny",
    "whisper": "sbdhkfl/whisper-tiny-stt",
}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass


def ensure_dirs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def log_metrics(name: str, metrics: dict[str, Any]) -> None:
    ensure_dirs()
    path = REPORTS / "metrics.json"
    data = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data[name] = {**metrics, "logged_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def set_cpu_threads(n: int = 8) -> None:
    import torch
    threads = min(n, os.cpu_count() or 4)
    torch.set_num_threads(threads)
    print(f"[cpu] torch threads={threads}")
