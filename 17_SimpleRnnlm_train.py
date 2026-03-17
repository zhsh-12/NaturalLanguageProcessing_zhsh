from dataset import ptb
from package.simple_rnnlm import SimpleRnnlm
from package.optimizer import SGD
from package.trainer import RnnlmTrainer

#设定超参数
batch_size = 10
wordvec_size = 100
hidden_size = 100 #RNN的隐藏状态向量的元素个数
time_size = 5 #RNN的展开大小
lr = 0.1
max_epoch = 100

#读入训练数据
corpus, word_to_id, id_to_word = ptb.load_data('train')
corpus_size = 1000 
corpus = corpus[:corpus_size]
vocab_size = int(max(corpus) + 1) #记录不同ID词汇表的实际大小【从0开始】
xs = corpus[:-1] #输入： 第1个单词ID - 倒数第2个单词ID
ts = corpus[1:] #输出（监督标签）: 第2个单词ID - 最后1个单词ID 【逻辑：输入第1个单词，能预测第2个单词】

#生成模型
model = SimpleRnnlm(vocab_size, wordvec_size, hidden_size)
optimizer = SGD(lr)
trainer = RnnlmTrainer(model, optimizer)

trainer.fit(xs, ts, max_epoch, batch_size, time_size)
trainer.plot()



