# Hallucination Detector

A tool that checks an AI-written answer against a source document, sentence by sentence, and flags which claims are supported, contradicted, or not mentioned.

**Status: work in progress**

## Demo

![Demo screenshot](demo.png)

## How it works

1. Split the AI answer into individual sentences (NLTK).
2. Compare each sentence with the source text using a pretrained NLI (natural language inference) model from Hugging Face.
3. Label each sentence:
   - ENTAILMENT: supported by the source
   - CONTRADICTION: conflicts with the source (likely hallucination)
   - NEUTRAL: the source does not say (unverified)

## Tech stack

Python, PyTorch, Hugging Face Transformers, NLTK, Gradio

## Progress so far

- [x] Environment set up (Python virtual environment, libraries installed)
- [x] Sentence splitting working (step6.py)
- [x] Single claim check working (step7.py)
- [x] Model comparison: deberta-v3-small vs deberta-v3-base
- [x] Whole-answer checker (step8.py)
- [x] Gradio web interface with colour highlighting
- [x] Evaluation on a public benchmark (precision, recall, F1)
- [ ] Live deployment

## Model comparison (5 test claims)

Source text: "The Eiffel Tower is in Paris. It was completed in 1889."

| Claim | deberta-v3-small | deberta-v3-base |
|---|---|---|
| The Eiffel Tower is in Paris. | neutral 0.70 (wrong) | entailment 0.996 (correct) |
| The Eiffel Tower is located in Paris. | entailment 0.995 | entailment 0.998 |
| The Eiffel Tower was completed in 1889. | entailment 0.986 | entailment 0.995 |
| The Eiffel Tower was completed in 1925. | contradiction 0.999 | contradiction 1.000 |
| The Eiffel Tower is very tall. | neutral 0.996 | neutral 0.984 |

Finding: the small model marked an exact copy of a source sentence as unverified, while the base model got all five right. This is only 5 claims, so it will be re-checked on a proper benchmark.
## Benchmark (HaluEval QA)

Evaluated deberta-v3-base on 500 random HaluEval QA examples (222 hallucinated, 278 correct) that were not used to choose the settings. Each question and answer was turned into the claim "The answer to the question ... is ...", then checked against the source passage.

| Rule | Precision | Recall | Accuracy |
|---|---|---|---|
| Flag if not entailment | 0.58 | 0.73 | 0.64 (+/- 0.04) |
| Flag only if contradiction | 0.87 | 0.36 | 0.69 (+/- 0.04) |

Baseline: always predicting "not hallucinated" gives 0.56 accuracy.

What this means: a contradiction flag is right about 87% of the time, but the detector misses roughly 6 in 10 hallucinations. Flagging everything that is not clearly supported catches more (73%) but wrongly flags about 43% of correct answers.

Wording matters: on a 100-example test, the declarative claim wording scored about 5 to 9 points higher accuracy than joining the question and answer directly.

Limits: the benchmark covers question-answer pairs, while the demo app checks free sentences, so these numbers describe the model, not every use of the app.

## Known limitations

- Small NLI models can mislabel correct claims as unverified.
- Results depend on the model size and on how the claim is worded.

## Next steps

Build the web interface, evaluate on a labelled hallucination dataset, and deploy.