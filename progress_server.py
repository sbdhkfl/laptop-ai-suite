"""Live LAN progress dashboard for the Laptop AI Suite build (stdlib only).

Run:  .venv\\Scripts\\python.exe progress_server.py
Open on this PC or a phone on the same Wi-Fi: http://<LAN-IP>:8080
The page polls /api/status every 5 seconds and shows stage, ETA, next, and completed work.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
OUT = ROOT / "outputs"
PORT = 8080

# (key, title, log name, weight_seconds, kind)
STAGES = [
    ("cyber", "Cyber Defensive Tiny (Qwen2.5-0.5B + LoRA)", "train-cyber.log", 340, "sft"),
    ("tts", "TTS SpeechT5 Tiny (fine-tune + HiFi-GAN)", "train-tts.log", 230, "train"),
    ("vision", "Vision BLIP Tiny (LoRA captioner)", "train-vision.log", 260, "train"),
    ("diffusion", "Image Tiny Diffusion (from-scratch UNet)", "train-diffusion.log", 530, "train"),
    ("router", "Router DistilBERT Tiny (Banking77)", "train-router.log", 380, "train"),
    ("embed", "Embed MiniLM Tiny (all-NLI pairs)", "train-embed.log", 140, "train"),
    ("whisper", "Whisper Tiny STT (LibriSpeech)", "train-whisper.log", 200, "train"),
    ("code", "Code Qwen Tiny (HumanEval LoRA)", "train-code.log", 545, "sft"),
    ("agentic", "Agentic Qwen Tiny (tool-use LoRA)", "train-agentic.log", 640, "sft"),
    ("math", "Math Qwen Tiny (GSM8K LoRA)", "train-math.log", 560, "sft"),
]
SLUG_BY_KEY = {
    "cyber": "cyber-defensive-tiny", "tts": "tts-speecht5-tiny", "vision": "vision-blip-tiny",
    "diffusion": "image-tiny-diffusion", "router": "router-distilbert-tiny",
    "embed": "embed-minilm-tiny", "whisper": "whisper-tiny-stt", "code": "code-qwen-tiny",
    "agentic": "agentic-qwen-tiny", "math": "math-qwen-tiny",
}
EXPECTED_STEPS = {"code": 32, "agentic": 36, "math": 32, "cyber": 32}
REPO_KEYS = ["cyber", "agentic", "code", "math", "tts", "vision", "diffusion", "router", "embed", "whisper"]

STATUS_RE = re.compile(r"step\s+(\d+)/(\d+)\s+loss=([\d.]+)\s+elapsed=([\d.]+)s")
STATUS_RE2 = re.compile(r"step\s+(\d+)\s+loss=([\d.]+)\s+elapsed=([\d.]+)s")


def _read_text(path: Path) -> str:
    """Read UTF-8 or PowerShell UTF-16LE redirected logs cleanly."""
    try:
        raw = path.read_bytes()
    except Exception:
        return ""
    if raw[:4] == b"\xff\xfe" or b"\x00" in raw[:400]:
        try:
            return raw.decode("utf-16-le", errors="replace").replace("\x00", "").lstrip("\ufeff")
        except Exception:
            pass
    return raw.decode("utf-8", errors="replace").replace("\x00", "").lstrip("\ufeff")


def _tail(path: Path, n: int = 8) -> list[str]:
    try:
        lines = _read_text(path).splitlines()
        return [ln for ln in lines if ln.strip()][-n:]
    except Exception:
        return []


def _parse_log(log_name: str, key: str) -> dict | None:
    path = OUT / log_name
    if not path.exists():
        return None
    txt = _read_text(path)
    matches = STATUS_RE.findall(txt)
    if matches:
        step, target, loss, elapsed = matches[-1]
        step, target, loss, elapsed = int(step), int(target), float(loss), float(elapsed)
        saved = "saved adapter" in txt
        generating = "sample for" in txt and not saved
        return {"step": step, "target": target, "loss": loss, "elapsed": elapsed,
                "saved": saved, "generating": generating}
    matches2 = STATUS_RE2.findall(txt)
    if matches2:
        step, loss, elapsed = matches2[-1]
        step, loss, elapsed = int(step), float(loss), float(elapsed)
        target = EXPECTED_STEPS.get(key, 60)
        meta = {}
        try:
            meta = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
        except Exception:
            pass
        return {"step": step, "target": target, "loss": loss, "elapsed": elapsed,
                "saved": "saved" in txt, "generating": False}
    if "trainable params" in txt or "rows=" in txt or "step 1/" in txt:
        return {"step": 0, "target": EXPECTED_STEPS.get(key, 30), "loss": None, "elapsed": 0.0,
                "saved": "saved" in txt, "generating": False, "just_started": True}
    if "sample" in txt or "WER" in txt:
        return {"step": 1, "target": 1, "loss": None, "elapsed": 0.0, "saved": True, "generating": False}
    return {"step": 0, "target": EXPECTED_STEPS.get(key, 30), "loss": None, "elapsed": 0.0,
            "saved": False, "generating": False, "just_started": True}


def build_status() -> dict:
    try:
        metrics = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
    except Exception:
        metrics = {}
    try:
        uploads = json.loads((REPORTS / "upload_results.json").read_text(encoding="utf-8"))
    except Exception:
        uploads = {}
    try:
        app_state = json.loads((REPORTS / "app_status.json").read_text(encoding="utf-8"))
    except Exception:
        app_state = {"status": "in_progress", "note": "Aegis desktop app layer being built by parallel subagent"}

    stages = []
    for key, title, log_name, weight, kind in STAGES:
        slug = SLUG_BY_KEY[key]
        log_path = OUT / log_name
        entry = {"key": key, "title": title, "slug": slug, "weight": weight, "kind": kind,
                 "log_tail": _tail(log_path, 6), "status": "pending", "progress": 0.0,
                 "remaining_seconds": weight, "detail": "queued"}
        m = metrics.get(slug)
        if m:
            entry["status"] = "done"
            entry["progress"] = 1.0
            entry["remaining_seconds"] = 0
            entry["duration_seconds"] = float(m.get("train_seconds", weight))
            bits = []
            if m.get("eval_accuracy") is not None:
                bits.append(f"accuracy {m['eval_accuracy']*100:.1f}%")
            if m.get("eval_wer") is not None:
                bits.append(f"WER {m['eval_wer']*100:.2f}%")
            if m.get("eval_top1_accuracy") is not None:
                bits.append(f"top-1 {m['eval_top1_accuracy']*100:.0f}%")
            if m.get("final_loss") is not None:
                bits.append(f"loss {float(m['final_loss']):.3f}")
            bits.append(f"{entry['duration_seconds']:.0f}s")
            entry["detail"] = " · ".join(bits)
        else:
            parsed = _parse_log(log_name, key)
            if parsed and (parsed["step"] > 0 or parsed.get("just_started")):
                entry["status"] = "running"
                target = max(1, parsed["target"])
                step = parsed["step"]
                if parsed.get("saved") or step >= target:
                    entry["progress"] = 0.97
                    entry["remaining_seconds"] = 80
                    entry["detail"] = "training done · generating evaluation samples"
                elif parsed.get("generating"):
                    entry["progress"] = 0.97
                    entry["remaining_seconds"] = 40
                    entry["detail"] = "generating evaluation samples"
                else:
                    entry["progress"] = min(0.95, step / target)
                    if step > 0 and parsed["elapsed"] > 0:
                        rate = parsed["elapsed"] / step
                        entry["remaining_seconds"] = max(5, (target - step) * rate + 100)
                        entry["detail"] = f"step {step}/{target} · loss {parsed['loss']:.3f} · {rate:.1f}s/step"
                    else:
                        entry["remaining_seconds"] = weight
                        entry["detail"] = "loading model / preparing batches"
                entry["step"] = step
                entry["target"] = target
                entry["loss"] = parsed["loss"]
                entry["elapsed"] = parsed["elapsed"]
        stages.append(entry)

    # upload stage
    done_repos = [k for k in REPO_KEYS if k in uploads]
    n_up = len(done_repos)
    upload_weight = 120
    upload_entry = {
        "key": "upload", "title": "Model cards + Hugging Face uploads (10 repos)", "kind": "ops",
        "weight": upload_weight,
        "status": "done" if n_up >= 10 else ("running" if n_up > 0 else "pending"),
        "progress": n_up / 10.0,
        "remaining_seconds": 0 if n_up >= 10 else (10 - n_up) * 20,
        "detail": f"{n_up}/10 uploaded: " + ", ".join(done_repos),
        "log_tail": [],
    }
    final_done = (REPORTS / "pipeline_complete.txt").exists()
    final_entry = {
        "key": "final", "title": "Final verification + GitHub push", "kind": "ops",
        "weight": 60,
        "status": "done" if final_done else "pending",
        "progress": 1.0 if final_done else 0.0,
        "remaining_seconds": 0 if final_done else 60,
        "detail": "published and verified" if final_done else "waiting for training/upload to finish",
        "log_tail": [],
    }
    stages.append(upload_entry)
    stages.append(final_entry)

    # overall weighted progress
    total_weight = sum(s["weight"] for s in stages)
    done_weight = 0.0
    remaining = 0.0
    for s in stages:
        if s["status"] == "done":
            done_weight += s["weight"]
        else:
            done_weight += s["weight"] * s["progress"]
            remaining += s["remaining_seconds"]
    overall = done_weight / total_weight if total_weight else 0.0

    running = [s for s in stages if s["status"] == "running"]
    pending = [s for s in stages if s["status"] == "pending"]
    current = running[0] if running else (pending[0] if pending else None)
    next_stage = None
    if running and len(running) > 1:
        next_stage = pending[0] if pending else None
    elif running:
        next_stage = pending[0] if pending else None
    elif pending:
        next_stage = pending[1] if len(pending) > 1 else None

    public_url = ""
    try:
        cf_txt = (REPORTS / "cloudflared.err.log").read_text(encoding="utf-8", errors="replace")
        m = re.findall(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", cf_txt)
        if m:
            public_url = m[-1]
    except Exception:
        pass

    return {
        "generated_at": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S"),
        "overall_progress": round(overall, 4),
        "eta_seconds": int(round(remaining)),
        "eta_text": f"{int(remaining)//60}m {int(remaining)%60:02d}s",
        "current": current,
        "running": running,
        "next": next_stage,
        "stages": stages,
        "app": app_state,
        "complete": final_done,
        "phone_url": "http://192.168.1.170:8080",
        "public_url": public_url,
    }


DASHBOARD = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Laptop AI Suite — Live Progress</title>
<style>
  :root { --bg:#0b1020; --card:#141b33; --card2:#1b2444; --text:#eaf0ff; --muted:#95a3c9; --accent:#6ea8ff; --green:#3ddc97; --amber:#ffc857; --red:#ff6b6b; --line:#2a365f; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:radial-gradient(1200px 500px at 20% -10%,#1b2a5c 0%,var(--bg) 55%); color:var(--text); padding:14px; }
  .wrap { max-width:980px; margin:0 auto; }
  h1 { font-size:1.25rem; margin:0 0 4px; }
  .sub { color:var(--muted); font-size:.82rem; margin-bottom:12px; }
  .card { background:linear-gradient(180deg,var(--card2),var(--card)); border:1px solid var(--line); border-radius:16px; padding:14px; margin-bottom:12px; box-shadow:0 8px 24px rgba(0,0,0,.25); }
  .row { display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; }
  .big { font-size:1.45rem; font-weight:700; letter-spacing:-.02em; }
  .muted { color:var(--muted); font-size:.85rem; }
  .pill { font-size:.72rem; font-weight:700; text-transform:uppercase; letter-spacing:.06em; padding:4px 9px; border-radius:999px; display:inline-block; }
  .pill.running { background:rgba(110,168,255,.18); color:var(--accent); }
  .pill.done { background:rgba(61,220,151,.16); color:var(--green); }
  .pill.pending { background:rgba(149,163,201,.14); color:var(--muted); }
  .bar { height:16px; background:#0b1228; border:1px solid var(--line); border-radius:999px; overflow:hidden; margin-top:10px; }
  .bar > i { display:block; height:100%; width:0%; background:linear-gradient(90deg,#4d8dff,#3ddc97); transition:width .6s ease; }
  .bar.slim { height:10px; margin-top:7px; }
  .eta { font-size:1.05rem; font-weight:700; color:var(--amber); }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  @media (max-width:680px) { .grid { grid-template-columns:1fr; } body { padding:10px; } .big { font-size:1.2rem; } }
  .stage { border:1px solid var(--line); border-radius:12px; padding:10px 11px; margin-top:8px; background:rgba(11,18,40,.45); }
  .stage.done { border-color:rgba(61,220,151,.35); }
  .stage.running { border-color:rgba(110,168,255,.6); }
  .stage-title { font-weight:650; font-size:.95rem; }
  .stage-meta { color:var(--muted); font-size:.8rem; margin-top:3px; }
  pre { margin:8px 0 0; padding:8px; background:#080d1d; border-radius:8px; border:1px solid var(--line); color:#b9c7ea; font-size:.72rem; white-space:pre-wrap; word-break:break-word; max-height:150px; overflow:auto; }
  .url { font-family:ui-monospace,Consolas,monospace; font-size:.85rem; color:#cfe0ff; background:#080d1d; padding:6px 9px; border-radius:8px; border:1px solid var(--line); display:inline-block; margin-top:4px; }
  .dot { width:9px; height:9px; border-radius:50%; display:inline-block; margin-right:6px; background:var(--muted); }
  .dot.running { background:var(--accent); box-shadow:0 0 10px var(--accent); animation:pulse 1.4s infinite; }
  .dot.done { background:var(--green); }
  @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:.35; } }
  a { color:var(--accent); }
</style>
</head>
<body>
<div class="wrap">
  <div class="row">
    <div><h1>Laptop AI Suite — Live Progress</h1><div class="sub">10 tiny models · trained on this laptop · updates every 5 seconds</div></div>
    <div class="muted" style="text-align:right">Last update: <span id="ts">—</span><br>Next refresh in <b id="count">5</b>s</div>
  </div>

  <div class="card">
    <div class="row">
      <div><div class="muted">Overall progress</div><div class="big" id="pct">0%</div></div>
      <div style="text-align:right"><div class="muted">Estimated time remaining</div><div class="eta" id="eta">—</div></div>
    </div>
    <div class="bar"><i id="overall"></i></div>
    <div class="muted" id="summary" style="margin-top:8px">Loading...</div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="row"><div class="muted">Current stage</div><span id="curPill" class="pill running">—</span></div>
      <div class="big" id="curTitle" style="margin-top:6px">—</div>
      <div class="muted" id="curDetail" style="margin-top:5px">—</div>
      <div class="bar slim"><i id="curBar"></i></div>
      <div class="muted" id="curRemain" style="margin-top:6px"></div>
      <pre id="curLog">waiting for log...</pre>
    </div>
    <div class="card">
      <div class="muted">Running now</div>
      <div id="running"></div>
      <div class="muted" style="margin-top:12px">Next up</div>
      <div class="big" id="nextTitle" style="font-size:1.02rem;margin-top:4px">—</div>
      <div class="muted" id="nextDetail" style="margin-top:4px"></div>
      <div class="muted" style="margin-top:12px">Aegis agent app (parallel)</div>
      <div class="stage-title" id="appTitle" style="font-size:.9rem;margin-top:3px">—</div>
      <div class="stage-meta" id="appNote"></div>
    </div>
  </div>

  <div class="card">
    <div class="muted" style="margin-bottom:4px">Pipeline stages</div>
    <div id="stages"></div>
  </div>

  <div class="card">
    <div class="muted">View this page from your phone (works on Wi-Fi or cellular)</div>
    <div class="url" id="publicUrl" style="font-size:.95rem">loading...</div>
    <div class="muted" style="margin-top:8px">Same-Wi-Fi LAN address (may need Windows Firewall approval):</div>
    <div class="url" id="phoneUrl">http://192.168.1.170:8080</div>
  </div>
</div>
<script>
let countdown = 5;
function esc(s){ return String(s ?? '').replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])); }
function fmtEta(sec){ sec = Math.max(0, Math.round(sec)); const m = Math.floor(sec/60), s = sec%60; return m ? `${m}m ${String(s).padStart(2,'0')}s` : `${s}s`; }
function pill(status){ return `<span class="pill ${status}">${status}</span>`; }
function render(d){
  document.getElementById('ts').textContent = d.generated_at;
  document.getElementById('phoneUrl').textContent = d.phone_url;
  document.getElementById('publicUrl').textContent = d.public_url || 'tunnel starting...';
  const pct = Math.round(d.overall_progress * 100);
  document.getElementById('pct').textContent = pct + '%';
  document.getElementById('overall').style.width = pct + '%';
  document.getElementById('eta').textContent = d.complete ? 'Done 🎉' : ('~' + d.eta_text);
  const done = d.stages.filter(s => s.status === 'done').length;
  document.getElementById('summary').textContent = d.complete ? 'All tasks complete!' : `${done}/${d.stages.length} stages done · ${d.running.length} running · ETA updates live from training logs`;
  if (d.current) {
    document.getElementById('curPill').textContent = d.current.status;
    document.getElementById('curPill').className = 'pill ' + d.current.status;
    document.getElementById('curTitle').textContent = d.current.title;
    document.getElementById('curDetail').textContent = d.current.detail || '';
    document.getElementById('curBar').style.width = Math.round(d.current.progress * 100) + '%';
    document.getElementById('curRemain').textContent = d.current.status === 'running' ? ('Time remaining for this stage: ~' + fmtEta(d.current.remaining_seconds)) : '';
    document.getElementById('curLog').textContent = (d.current.log_tail || []).join('\n') || 'no log lines yet';
  }
  const runEl = document.getElementById('running');
  if (d.running.length === 0) {
    runEl.innerHTML = '<div class="muted" style="margin-top:6px">Nothing actively training right now.</div>';
  } else {
    runEl.innerHTML = d.running.map(s => `<div class="stage running">
      <div class="row"><span class="stage-title"><span class="dot running"></span>${esc(s.title)}</span>${pill(s.status)}</div>
      <div class="stage-meta">${esc(s.detail || '')}</div>
      <div class="bar slim"><i style="width:${Math.round(s.progress*100)}%"></i></div>
      <div class="stage-meta">stage ETA: ~${fmtEta(s.remaining_seconds)}</div>
    </div>`).join('');
  }
  document.getElementById('nextTitle').textContent = d.next ? d.next.title : '—';
  document.getElementById('nextDetail').textContent = d.next ? (d.next.detail || '') : 'Nothing queued';
  document.getElementById('appTitle').textContent = (d.app && d.app.title) || 'Aegis agent app';
  document.getElementById('appNote').textContent = (d.app && d.app.note) || '';
  document.getElementById('stages').innerHTML = d.stages.map(s => `<div class="stage ${s.status}">
    <div class="row"><span class="stage-title"><span class="dot ${s.status}"></span>${esc(s.title)}</span>${pill(s.status)}</div>
    <div class="stage-meta">${esc(s.detail || '')}${s.status === 'running' && s.remaining_seconds ? ' · ~' + fmtEta(s.remaining_seconds) + ' left' : ''}</div>
    <div class="bar slim"><i style="width:${Math.round(s.progress*100)}%"></i></div>
  </div>`).join('');
}
async function refresh(){
  try { const r = await fetch('/api/status', {cache:'no-store'}); render(await r.json()); }
  catch(e) { document.getElementById('summary').textContent = 'Connection lost, retrying...'; }
  countdown = 5;
}
setInterval(() => { countdown -= 1; if (countdown < 0) countdown = 0; document.getElementById('count').textContent = countdown; }, 1000);
setInterval(refresh, 5000);
refresh();
</script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, content_type: str):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/status":
            body = json.dumps(build_status(), ensure_ascii=False).encode("utf-8")
            self._send(200, body, "application/json; charset=utf-8")
        elif path in ("/", "/index.html"):
            self._send(200, DASHBOARD.encode("utf-8"), "text/html; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")


def main():
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"Progress dashboard: http://192.168.1.170:{PORT} (bound 0.0.0.0:{PORT})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
