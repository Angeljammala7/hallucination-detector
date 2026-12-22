import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "cross-encoder/nli-deberta-v3-base"
N = 100  # smaller so the comparison finishes faster

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

ds = load_dataset("pminervini/HaluEval", "qa_samples", split="data")
ds = ds.shuffle(seed=42).select(range(N))

TEMPLATES = {
    "question + answer": lambda q, a: f"{q} {a}",
    "declarative": lambda q, a: f'The answer to the question "{q}" is {a}.',
    "answer only": lambda q, a: a,
}

RULES = {
    "Rule A (not entailment)": lambda label: label != "entailment",
    "Rule B (contradiction)": lambda label: label == "contradiction",
}


def predict(knowledge, claim):
    inputs = tokenizer(
        knowledge, claim,
        return_tensors="pt", truncation="only_first", max_length=512,
    )
    with torch.no_grad():
        logits = model(**inputs).logits
    return model.config.id2label[int(torch.argmax(logits, dim=-1))]


def scores(rows, flag_fn):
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
    return precision, recall, f1, (tp + tn) / len(rows)


total_hall = sum(1 for ex in ds if ex["hallucination"] == "yes")
print(f"Hallucinations in sample: {total_hall} of {N}")
print(f"Baseline (flag everything): accuracy {total_hall / N:.2f}")

for t_name, make_claim in TEMPLATES.items():
    rows = []
    for ex in ds:
        label = predict(ex["knowledge"], make_claim(ex["question"], ex["answer"]))
        rows.append((ex["hallucination"] == "yes", label))
    print(f"\nTemplate: {t_name}")
    for r_name, fn in RULES.items():
        p, r, f1, acc = scores(rows, fn)
        print(f"  {r_name}: precision {p:.2f} | recall {r:.2f} | F1 {f1:.2f} | accuracy {acc:.2f}")