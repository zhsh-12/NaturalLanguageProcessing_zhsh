import numpy as np
import matplotlib.pyplot as plt
from package.util import preprocess, create_co_matrix, ppmi

text = 'You say goodbye and i say hello.'
corpus, word_to_id, id_to_word = preprocess(text)
vocab_size = len(id_to_word)
C = create_co_matrix(corpus, vocab_size, window_size=1)
W = ppmi(C)

#SVD
U, S, V = np.linalg.svd(W)

np.set_printoptions(precision=3) #设置打印的有效位数为3位
print(C[0]) #共现矩阵：[0 1 0 0 0 0 0]
print(W[0]) #PPMI矩阵：[0.    1.807 0.    0.    0.    0.    0.   ]
print(U[0]) #SVD：[-1.110e-16  3.409e-01 -1.205e-01 -4.163e-16 -1.110e-16 -9.323e-01 -2.426e-17]

#绘图
for word, word_id in word_to_id.items():
    plt.annotate(word, (U[word_id, 0], U[word_id, 1]))
plt.scatter(U[:, 0], U[:, 1], alpha=0.5)
plt.show()
