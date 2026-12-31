"""Create public Hugging Face model repos and upload each trained output folder."""
from __future__ import annotations

import argparse
import json
import time

from .common import MODEL_REPOS, OUT, REPORTS

SLUG_BY_KEY = {
    "cyber": "cyber-defensive-tiny",
    "agentic": "agentic-qwen-tiny",
    "code": "code-qwen-tiny",
    "math": "math-qwen-tiny",
    "tts": "tts-speecht5-tiny",
    "vision": "vision-blip-tiny",
    "diffusion": "image-tiny-diffusion",
    "router": "router-distilbert-tiny",
    "embed": "embed-minilm-tiny",
    "whisper": "whisper-tiny-stt",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="subset of model keys")
    args = ap.parse_args()
    from huggingface_hub import HfApi, get_token

    token = get_token()
    if not token:
        raise SystemExit("No Hugging Face token available. Run `hf auth login` first.")
    api = HfApi(token=token)
    user = api.whoami()["name"]
    keys = args.only or list(MODEL_REPOS)
    results = {}
    out_path = REPORTS / "upload_results.json"
    if out_path.exists():
        try:
            results = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            results = {}
    for key in keys:
        slug = SLUG_BY_KEY[key]
        repo_id = MODEL_REPOS[key]
        folder = OUT / slug
        if not folder.exists() or not (folder / "README.md").exists():
            print(f"[skip] {key}: missing {folder} or README.md")
            continue
        print(f"[upload] {slug} -> {repo_id} ...", flush=True)
        t0 = time.time()
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
        api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="model",
                          commit_message=f"Upload {slug} from Laptop AI Suite")
        url = f"https://huggingface.co/{repo_id}"
        results[key] = {"repo_id": repo_id, "url": url, "seconds": round(time.time() - t0, 1),
                        "files": sorted(p.name for p in folder.iterdir())}
        print(f"[done] {url} ({time.time()-t0:.1f}s)", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
