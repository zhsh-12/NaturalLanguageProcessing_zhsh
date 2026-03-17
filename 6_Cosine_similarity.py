from package.util import preprocess, create_co_matrix, cos_similarity

text = 'You say goodbye and i say hello.'
corpus, word_to_id, id_to_word = preprocess(text)
vocab_size = len(word_to_id)
print(vocab_size)
print(len(corpus))
print(word_to_id)
print(id_to_word)
print(corpus)
C = create_co_matrix(corpus, vocab_size)

C0 = C[word_to_id['you']] #you的单词向量：[0 1 0 0 0 0 0]
C1 = C[word_to_id['i']] #i的单词向量：[0 1 0 1 0 0 0]
# print(C0)
# print(C1)

print(cos_similarity(C0, C1)) #相似度：0.7071067691154799
