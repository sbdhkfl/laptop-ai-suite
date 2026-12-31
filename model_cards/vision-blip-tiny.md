---
license: bsd-3-clause
library_name: peft
pipeline_tag: image-to-text
base_model: Salesforce/blip-image-captioning-base
tags:
  - vision
  - image-captioning
  - blip
  - lora
  - peft
  - tiny
  - cpu-friendly
---

# Vision BLIP Tiny

**Laptop-sized image captioner (BLIP base + LoRA)**

Part of the [Laptop AI Suite](https://github.com/sbdhkfl/laptop-ai-suite): 10 tiny models built on an Intel i7-1260P ultrabook with 16 GB RAM and no CUDA GPU.

## Model details

- **Base model / approach:** `Salesforce/blip-image-captioning-base`
- **Task:** Laptop-sized image captioner (BLIP base + LoRA)
- **Repo:** `sbdhkfl/vision-blip-tiny`

## Training metrics

- **base_model**: Salesforce/blip-image-captioning-base
- **dataset**: synthetic shape-count-color captions (48 images)
- **train_rows**: 44
- **steps**: 24
- **batch_size**: 2
- **final_loss**: 0.3193
- **train_seconds**: 260.7

## Benchmark comparison

- **Held-out synthetic shape/count/colour captioning (30 images, unseen seeds):** exact match **33.3%** vs base BLIP 0.0%; component accuracy count 33.3%, shape 96.7%, colour 100.0%, background 100.0%.
- **Top-model reference:** COCO Karpathy test CIDEr — BLIP-2 ViT-g OPT-2.7B 145.8, BLIP (ViT-L) 136.7, BLIP-base reference 131.4 (different dataset/metric from the synthetic local eval).
- [Full benchmark comparison](https://github.com/sbdhkfl/laptop-ai-suite/blob/master/reports/BENCHMARKS.md)

## Usage

```python
from PIL import Image
from peft import PeftModel
from transformers import AutoProcessor, BlipForConditionalGeneration
p = AutoProcessor.from_pretrained("sbdhkfl/vision-blip-tiny")
base = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
model = PeftModel.from_pretrained(base, "sbdhkfl/vision-blip-tiny")
img = Image.open("image.png").convert("RGB")
enc = p(images=img, return_tensors="pt")
print(p.decode(model.generate(pixel_values=enc["pixel_values"], max_new_tokens=24)[0], skip_special_tokens=True))
```

## Notes & limitations

- LoRA fine-tune of BLIP base on 44 synthetic shape/count/colour images.
- Retains general BLIP captioning ability while adapting to the synthetic visual-reasoning set; demo-scale.

## Evaluation samples

```json
[
  {
    "reference": "a picture of three red triangles on a black background",
    "prediction": "a picture of two red triangles on a black background"
  },
  {
    "reference": "a picture of three red squares on a white background",
    "prediction": "a picture of two red squares on a white background"
  },
  {
    "reference": "a picture of one yellow triangle on a gray background",
    "prediction": "a picture of two yellow triangles on a gray background"
  },
  {
    "reference": "a picture of two red triangles on a black background",
    "prediction": "a picture of two red triangles on a black background"
  }
]
```


## Reproducibility

Training code, data generators, metrics, and evaluation samples live at https://github.com/sbdhkfl/laptop-ai-suite.
