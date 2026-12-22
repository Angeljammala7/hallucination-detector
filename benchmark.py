import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "cross-encoder/nli-deberta-v3-base"
N = 200  # number of examples to test

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

ds = load_dataset("pminervini/HaluEval", "qa_samples", split="data")
ds = ds.shuffle(seed=42).select(range(N))


def predict(knowledge, question, answer):
    claim = f"{question} {answer}"
    inputs = tokenizer(
        knowledge, claim,
        return_tensors="pt", truncation="only_first", max_length=512,
    )
    with torch.no_grad():
        logits = model(**inputs).logits
    best = int(torch.argmax(logits, dim=-1))
    return model.config.id2label[best]


rows = []
for i, ex in enumerate(ds):
    label = predict(ex["knowledge"], ex["question"], ex["answer"])
    rows.append((ex["hallucination"] == "yes", label))
    if (i + 1) % 50 == 0:
        print(f"{i + 1}/{N} done")


def scores(flag_fn):
    tp = fp = fn = tn = 0
    for is_hall, label in rows:
        flagged = flag_fn(label)
        if is_hall and flagged:
            tp += 1
        elif not is_hall and flagged:
            fp += 1
        elif is_hall and not flagged:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(rows)
    return precision, recall, f1, accuracy


print("\nTrue hallucinations in sample:", sum(1 for h, _ in rows if h), "of", len(rows))
for name, fn in [
    ("Rule A: flag if NOT entailment", lambda l: l != "entailment"),
    ("Rule B: flag only if contradiction", lambda l: l == "contradiction"),
]:
    p, r, f1, acc = scores(fn)
    print(f"{name}: precision {p:.2f} | recall {r:.2f} | F1 {f1:.2f} | accuracy {acc:.2f}")