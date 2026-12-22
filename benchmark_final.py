import math
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "cross-encoder/nli-deberta-v3-base"
N = 500

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

ds = load_dataset("pminervini/HaluEval", "qa_samples", split="data")
ds = ds.shuffle(seed=7).select(range(N))  # fresh sample, different from earlier tests


def predict(knowledge, question, answer):
    claim = f'The answer to the question "{question}" is {answer}.'
    inputs = tokenizer(
        knowledge, claim,
        return_tensors="pt", truncation="only_first", max_length=512,
    )
    with torch.no_grad():
        logits = model(**inputs).logits
    return model.config.id2label[int(torch.argmax(logits, dim=-1))]


rows = []
for i, ex in enumerate(ds):
    label = predict(ex["knowledge"], ex["question"], ex["answer"])
    rows.append((ex["hallucination"] == "yes", label))
    if (i + 1) % 100 == 0:
        print(f"{i + 1}/{N} done")


def evaluate(flag_fn):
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
    n = len(rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    acc = (tp + tn) / n
    margin = 1.96 * math.sqrt(acc * (1 - acc) / n)
    print(f"  TP {tp} | FP {fp} | FN {fn} | TN {tn}")
    print(f"  precision {precision:.2f} | recall {recall:.2f} | F1 {f1:.2f}")
    print(f"  accuracy {acc:.2f} (about +/- {margin:.2f})")


total_hall = sum(1 for h, _ in rows if h)
print(f"\nHallucinations in sample: {total_hall} of {N}")
print(f"Baseline (flag everything): accuracy {total_hall / N:.2f}")
print("\nRule A (flag if not entailment):")
evaluate(lambda l: l != "entailment")
print("\nRule B (flag only if contradiction):")
evaluate(lambda l: l == "contradiction")