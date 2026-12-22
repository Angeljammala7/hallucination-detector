import torch
import nltk
from nltk.tokenize import sent_tokenize
from transformers import AutoTokenizer, AutoModelForSequenceClassification

nltk.download("punkt_tab", quiet=True)

MODEL_NAME = "cross-encoder/nli-deberta-v3-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()


def check_claim(source, claim):
    inputs = tokenizer(source, claim, return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    best = int(torch.argmax(probs))
    return model.config.id2label[best], probs[best].item()


def check_answer(source, answer):
    results = []
    for sentence in sent_tokenize(answer):
        label, confidence = check_claim(source, sentence)
        results.append((sentence, label, confidence))
    return results


source = (
    "The Eiffel Tower is in Paris, France. "
    "It was completed in 1889 and designed by the engineering company of Gustave Eiffel. "
    "It is made of wrought iron."
)

answer = (
    "The Eiffel Tower is in Paris. "
    "It was completed in 1925. "
    "It is made of wood. "
    "It is very popular with tourists."
)

for sentence, label, confidence in check_answer(source, answer):
    print(f"[{label.upper()} {confidence:.2f}] {sentence}")