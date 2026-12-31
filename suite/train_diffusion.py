"""Train a tiny unconditional diffusion model from scratch on 32x32 CIFAR-10 images."""
from __future__ import annotations

import json
import time

from .common import OUT, REPORTS, log_metrics, seed_everything, set_cpu_threads

SLUG = "image-tiny-diffusion"


def main() -> None:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from diffusers import DDPMPipeline, DDPMScheduler, DDIMScheduler, UNet2DModel
    from PIL import Image

    seed_everything(42)
    set_cpu_threads(10)
    out_dir = OUT / SLUG
    out_dir.mkdir(parents=True, exist_ok=True)

    print("loading CIFAR-10 subset...")
    ds = load_dataset("uoft-cs/cifar10", split="train[:2048]")
    xs = []
    for row in ds:
        img = row["img"].convert("RGB").resize((32, 32))
        arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
        xs.append(arr)
    data = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).contiguous()
    print("data", tuple(data.shape))

    torch.manual_seed(42)
    unet = UNet2DModel(
        sample_size=32, in_channels=3, out_channels=3,
        layers_per_block=1, block_out_channels=(32, 64),
        down_block_types=("DownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "UpBlock2D"),
        norm_num_groups=8, attention_head_dim=8,
    )
    n_params = sum(p.numel() for p in unet.parameters())
    print("unet params", n_params)
    noise_scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")
    opt = torch.optim.AdamW(unet.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 3
    batch_size = 32
    t0 = time.time()
    losses = []
    step = 0
    unet.train()
    for epoch in range(epochs):
        perm = torch.randperm(len(data))
        for i in range(0, len(data) - batch_size + 1, batch_size):
            x0 = data[perm[i:i + batch_size]]
            noise = torch.randn_like(x0)
            ts = torch.randint(0, noise_scheduler.config.num_train_timesteps, (batch_size,), dtype=torch.long)
            noisy = noise_scheduler.add_noise(x0, noise, ts)
            opt.zero_grad(set_to_none=True)
            pred = unet(noisy, ts).sample
            loss = F.mse_loss(pred, noise)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
            step += 1
        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f"[{SLUG}] epoch {epoch+1}/{epochs} step {step} loss={np.mean(losses[-20:]):.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    # generate samples with a fast DDIM scheduler
    unet.eval()
    ddim = DDIMScheduler.from_config(noise_scheduler.config)
    ddim.set_timesteps(30)
    gen = torch.randn(4, 3, 32, 32, generator=torch.Generator().manual_seed(7))
    for t in ddim.timesteps:
        with torch.no_grad():
            eps = unet(gen, t).sample
        gen = ddim.step(eps, t, gen).prev_sample
    imgs = ((gen.clamp(-1, 1) + 1) * 127.5).permute(0, 2, 3, 1).byte().cpu().numpy()
    tiles = [Image.fromarray(im).resize((128, 128), Image.Resampling.NEAREST) for im in imgs]
    grid = Image.new("RGB", (128 * 4, 128), (255, 255, 255))
    for i, im in enumerate(tiles):
        grid.paste(im, (i * 128, 0))
    grid.save(out_dir / "samples.png")
    grid.save(REPORTS / f"{SLUG}-samples.png")

    pipeline = DDPMPipeline(unet=unet, scheduler=ddim)
    pipeline.save_pretrained(out_dir)
    metrics = {"base_model": "from-scratch tiny UNet (2.1M-ish)",
               "slug": SLUG, "dataset": "uoft-cs/cifar10 train[:2048] 32x32",
               "steps": step, "epochs": epochs, "batch_size": batch_size,
               "final_loss": float(np.mean(losses[-20:])), "train_seconds": round(time.time() - t0, 1),
               "framework": "diffusers"}
    log_metrics(SLUG, metrics)
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
