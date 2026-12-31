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

- **base_model**: distilbert/distilbert-base-uncased
- **dataset**: PolyAI/banking77
- **train_rows**: 1800
- **eval_rows**: 300
- **steps**: 90
- **eval_accuracy**: 0.93
- **final_loss**: 0.2371
- **train_seconds**: 381.2

## Usage

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
tok = AutoTokenizer.from_pretrained("sbdhkfl/router-distilbert-tiny")
model = AutoModelForSequenceClassification.from_pretrained("sbdhkfl/router-distilbert-tiny")
enc = tok("I want to block my card", return_tensors="pt")
print(model(**enc).logits.argmax(-1), model.config.id2label)
```

## Notes & limitations

- Fine-tuned on 1,800 Banking77 utterances for 77 banking intents.
- Useful as a fast task/intent router; accuracy is reported on a 300-example test subset.

## Evaluation samples

```json
[
  {
    "text": "How do I locate my card?",
    "expected": "card_arrival",
    "predicted": "card_delivery_estimate"
  },
  {
    "text": "I still have not received my new card, I ordered over a week ago.",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "I ordered a card but it has not arrived. Help please!",
    "expected": "card_arrival",
    "predicted": "card_arrival"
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
    "predicted": "card_arrival"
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
    "predicted": "card_arrival"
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
    "predicted": "card_arrival"
  },
  {
    "text": "I've been waiting longer than expected for my card.",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "Why hasn't my card been delivered?",
    "expected": "card_arrival",
    "predicted": "card_delivery_estimate"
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
    "predicted": "card_not_working"
  },
  {
    "text": "How long should my new card take to arrive?",
    "expected": "card_arrival",
    "predicted": "card_delivery_estimate"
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
    "predicted": "card_delivery_estimate"
  },
  {
    "text": "I'm still waiting for delivery of my new card, why is it taking so long?",
    "expected": "card_arrival",
    "predicted": "card_arrival"
  },
  {
    "text": "I ordered a card a week ago, and it's still not here. What do I do?",
    "expected": "card_arrival",
    "predicted": "card_arrival"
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
