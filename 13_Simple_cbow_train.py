from package.simple_cbow import SimpleCBOW
from package.trainer import Trainer
from package.optimizer import Adam
from package.util import preprocess, create_contexts_target, convert_one_hot

#设置超参数
window_size = 1
hidden_size = 5
batch_size = 3
max_epoch = 1000

#处理文本数据
text = 'You say goodbye and I say hello.'
corpus, word_to_id, id_to_word = preprocess(text)
vocab_size = len(word_to_id)
contexts, target = create_contexts_target(corpus, window_size)
target = convert_one_hot(target, vocab_size)
contexts = convert_one_hot(contexts, vocab_size)

#设置模型、优化器、训练实例
model = SimpleCBOW(vocab_size, hidden_size)
optimizer = Adam()
trainer = Trainer(model, optimizer)

#进行训练
trainer.fit(contexts, target, max_epoch, batch_size)

#查看学习过程
trainer.plot()

#查看学习后的权重参数
word_vecs = model.word_vecs
for word_id, word in id_to_word.items():
    print(word, word_vecs[word_id])


