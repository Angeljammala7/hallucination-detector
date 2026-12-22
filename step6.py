import nltk
nltk.download("punkt_tab")

from nltk.tokenize import sent_tokenize

answer = "The Eiffel Tower is in Paris. It was completed in 1925. It is made of wood."

sentences = sent_tokenize(answer)

for i, s in enumerate(sentences):
    print(i + 1, "->", s)