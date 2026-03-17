import numpy as np
from dataset import ptb
from package.util import create_co_matrix, ppmi, most_similar
from sklearn.utils.extmath import randomized_svd

window_size = 2
wordvec_size = 100

corpus, word_to_id, id_to_word = ptb.load_data('train')
vocab_size = len(word_to_id)
print('Counting co-occurrence')
C = create_co_matrix(corpus, vocab_size, window_size)
print('Calculating ppmi')
W = ppmi(C, verbose=True)

print('Calculating SVD')
try:
    U, S, V = randomized_svd(W, n_components=wordvec_size, n_iter=5, random_state=None)
except:
    U, S, V = np.linalg.svd(W)

word_vecs = U[:, :wordvec_size]

querys = ['you', 'year', 'car', 'toyota']
for query in querys:
    most_similar(query, word_to_id, id_to_word, word_vecs, top=5)

