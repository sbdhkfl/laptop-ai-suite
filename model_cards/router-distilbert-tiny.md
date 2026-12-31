---
license: apache-2.0
library_name: transformers
pipeline_tag: text-classification
base_model: distilbert/distilbert-base-uncased
tags:
  - router
  - intent-classification
  - distilbert
  - tiny
  - cpu-friendly
---

# Router DistilBERT Tiny

**Fast intent router (DistilBERT on Banking77)**

Part of the [Laptop AI Suite](https://github.com/sbdhkfl/laptop-ai-suite): 10 tiny models built on an Intel i7-1260P ultrabook with 16 GB RAM and no CUDA GPU.

## Model details

- **Base model / approach:** `distilbert/distilbert-base-uncased`
- **Task:** Fast intent router (DistilBERT on Banking77)
- **Repo:** `sbdhkfl/router-distilbert-tiny`

## Training metrics

- **base_model**: distilbert-base-uncased
- **dataset**: PolyAI/banking77
- **train_rows**: 2464
- **eval_rows**: 3080
- **steps**: 154
- **eval_accuracy**: 0.7601
- **final_loss**: 1.493
- **train_seconds**: 772.8
- **per_class**: 32
- **epochs**: 2
- **label_coverage**: 77

## Benchmark comparison

- **Banking77 full test set (3,080 examples, 77 intents):** **76.0%** accuracy, macro-F1 0.748 (first-300 subset: 78.7%).
- **Top-model reference:** Banking77 full-data fine-tuned BERT **93.66%**, USE+ConveRT 93.36%, RoBERTa-Banking77 community model 93.51% (trained on all 10k train examples vs our 2,464 class-balanced subset).
- [Full benchmark comparison](https://github.com/sbdhkfl/laptop-ai-suite/blob/master/reports/BENCHMARKS.md)

## Usage

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
tok = AutoTokenizer.from_pretrained("sbdhkfl/router-distilbert-tiny")
model = AutoModelForSequenceClassification.from_pretrained("sbdhkfl/router-distilbert-tiny")
enc = tok("I want to block my card", return_tensors="pt")
print(model(**enc).logits.argmax(-1), model.config.id2label)
```

## Notes & limitations

- Retrained on a class-balanced 2,464-example Banking77 subset covering all 77 intents (32 per intent, 2 epochs, 154 CPU steps).
- Full 3,080-example Banking77 test-set accuracy is in the benchmark section above; useful as a fast task/intent router, not a frontier classifier.

## Evaluation samples

```json
[
  {
    "text": "How do I locate my card?",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "I still have not received my new card, I ordered over a week ago.",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "I ordered a card but it has not arrived. Help please!",
    "expected": "card_arrival",
    "predicted": "getting_spare_card"
  },
  {
    "text": "Is there a way to know when my card will arrive?",
    "expected": "card_arrival",
    "predicted": "card_delivery_estimate"
  },
  {
    "text": "My card has not arrived yet.",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "When will I get my card?",
    "expected": "card_arrival",
    "predicted": "card_delivery_estimate"
  },
  {
    "text": "Do you know if there is a tracking number for the new card you sent me?",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "i have not received my card",
    "expected": "card_arrival",
    "predicted": "order_physical_card"
  },
  {
    "text": "still waiting on that card",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "Is it normal to have to wait over a week for my new card?",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "How do I track my card?",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "How long does a card delivery take?",
    "expected": "card_arrival",
    "predicted": "card_delivery_estimate"
  },
  {
    "text": "I still don't have my card after 2 weeks.  What should I do?",
    "expected": "card_arrival",
    "predicted": "card_about_to_expire"
  },
  {
    "text": "still waiting on my new card",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "I am still waiting for my card after 1 week.  Is this ok?",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "I have been waiting longer than expected for my bank card, could you provide information on when it will arrive?",
    "expected": "card_arrival",
    "predicted": "card_delivery_estimate"
  },
  {
    "text": "I've been waiting longer than expected for my card.",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "Why hasn't my card been delivered?",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "Where is my new card? I have been waiting a week!",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "My card still hasn't arrived after 2 weeks. Is it lost?",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "I did not get my card yet, is it lost?",
    "expected": "card_arrival",
    "predicted": "lost_or_stolen_card"
  },
  {
    "text": "Status of the card I ordered.",
    "expected": "card_arrival",
    "predicted": "getting_spare_card"
  },
  {
    "text": "How long should my new card take to arrive?",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "I ordered my card 2 weeks ago and it still isn't here? What do I do?",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "My card has not arrived yet, where is it?",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "What is the tracking number for my card that was mailed?",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "I think something went wrong with my card delivery as I haven't received it yet.",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "I'm still waiting for delivery of my new card, why is it taking so long?",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "I ordered a card a week ago, and it's still not here. What do I do?",
    "expected": "card_arrival",
    "predicted": "getting_spare_card"
  },
  {
    "text": "i want to track the card you sent",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "My card hasn't arrived yet.",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "I was expecting my new card and am wondering why I haven't received it yet?",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  }
]
```


## Reproducibility

Training code, data generators, metrics, and evaluation samples live at https://github.com/sbdhkfl/laptop-ai-suite.
