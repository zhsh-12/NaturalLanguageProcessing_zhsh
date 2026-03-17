import numpy as np
from package.util import preprocess, create_co_matrix, ppmi

text = 'You say goodbye and i say hello.'
corpus, word_to_id, id_to_word = preprocess(text)
vocab_size = len(word_to_id)
C = create_co_matrix(corpus, vocab_size)
W = ppmi(C, verbose=False)

print("covariance matrix:")
print(C)
print("ppmi:")
print(W)