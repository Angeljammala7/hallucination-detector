import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "cross-encoder/nli-deberta-v3-base"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

source = "The Eiffel Tower is in Paris. It was completed in 1889."

claims = [
    "The Eiffel Tower is in Paris.",
    "The Eiffel Tower is located in Paris.",
    "The Eiffel Tower was completed in 1889.",
    "The Eiffel Tower was completed in 1925.",
    "The Eiffel Tower is very tall.",
]

for claim in claims:
    inputs = tokenizer(source, claim, return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    best = int(torch.argmax(probs))
    print(f"{model.config.id2label[best]:<14} {probs[best].item():.3f} | {claim}")