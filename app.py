import gradio as gr
import torch
import nltk
from nltk.tokenize import sent_tokenize
from transformers import AutoTokenizer, AutoModelForSequenceClassification

nltk.download("punkt_tab", quiet=True)

MODEL_NAME = "cross-encoder/nli-deberta-v3-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

LABEL_MAP = {
    "entailment": "SUPPORTED",
    "contradiction": "CONTRADICTED",
    "neutral": "NOT MENTIONED",
}


def check_claim(source, claim):
    inputs = tokenizer(source, claim, return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    best = int(torch.argmax(probs))
    return model.config.id2label[best], probs[best].item()


def detect(source, answer):
    if not source.strip() or not answer.strip():
        return []
    pieces = []
    for sentence in sent_tokenize(answer):
        label, confidence = check_claim(source, sentence)
        pieces.append((sentence + " ", LABEL_MAP[label]))
    return pieces


example_source = (
    "The Eiffel Tower is in Paris, France. "
    "It was completed in 1889 and designed by the engineering company of Gustave Eiffel. "
    "It is made of wrought iron."
)
example_answer = (
    "The Eiffel Tower is in Paris. "
    "It was completed in 1925. "
    "It is made of wood. "
    "It is very popular with tourists."
)

demo = gr.Interface(
    fn=detect,
    inputs=[
        gr.Textbox(lines=8, label="Source document"),
        gr.Textbox(lines=5, label="AI answer to check"),
    ],
    outputs=gr.HighlightedText(
        label="Result",
        show_legend=True,
        color_map={
            "SUPPORTED": "green",
            "CONTRADICTED": "red",
            "NOT MENTIONED": "orange",
        },
    ),
    title="Hallucination Detector",
    description="Paste a source document and an AI answer. Each sentence is checked against the source.",
    examples=[[example_source, example_answer]],
)

demo.launch()