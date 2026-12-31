---
license: mit
library_name: diffusers
pipeline_tag: text-to-image
tags:
  - diffusion
  - image-generation
  - ddpm
  - ddim
  - tiny
  - cpu-friendly
  - from-scratch
---

# Image Tiny Diffusion

**From-scratch 32×32 diffusion model that trains and runs on CPU**

Part of the [Laptop AI Suite](https://github.com/sbdhkfl/laptop-ai-suite): 10 tiny models built on an Intel i7-1260P ultrabook with 16 GB RAM and no CUDA GPU.

## Model details

- **Base model / approach:** `from-scratch tiny UNet`
- **Task:** From-scratch 32×32 diffusion model that trains and runs on CPU
- **Repo:** `sbdhkfl/image-tiny-diffusion`

## Training metrics

- **base_model**: from-scratch tiny UNet (702,499 params)
- **dataset**: uoft-cs/cifar10 train[:2048] 32x32
- **steps**: 192
- **epochs**: 3
- **batch_size**: 32
- **final_loss**: 0.1074
- **train_seconds**: 529.7
- **framework**: diffusers

## Benchmark comparison

- **CIFAR-10 32×32 unconditional FID:** **303.47** (512 generated vs 2048 test images, DDIM 30 steps).
- **Top-model reference:** CIFAR-10 FID — EDM 1.97 unconditional (1.79 class-conditional), DDPM 3.17, StyleGAN2-ADA 2.42 class-conditional (different protocols/sample counts/augmentation).
- [Full benchmark comparison](https://github.com/sbdhkfl/laptop-ai-suite/blob/master/reports/BENCHMARKS.md)

## Usage

```python
from diffusers import DDPMPipeline
pipe = DDPMPipeline.from_pretrained("sbdhkfl/image-tiny-diffusion")
img = pipe(num_inference_steps=30).images[0]
img.save("sample.png")
```

## Notes & limitations

- A real from-scratch diffusion model (tiny UNet) trained on 2,048 CIFAR-10 32×32 images.
- Outputs are 32×32 low-resolution samples; this is a CPU-feasible educational image generator, not a photorealistic model.


## Reproducibility

Training code, data generators, metrics, and evaluation samples live at https://github.com/sbdhkfl/laptop-ai-suite.
