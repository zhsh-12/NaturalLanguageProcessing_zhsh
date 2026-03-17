from dataset import ptb
from package.config import GPU
from package.better_rnnlm import BetterRnnlm
from package.optimizer import SGD
from package.trainer import RnnlmTrainer
from package.util import eval_perplexity, to_gpu

#设定超参数
wordvec_size = 650
hidden_size = 650
time_size = 35
batch_size = 20 #与训练器的默认值一致
lr = 20.0
max_epoch = 40
max_grad = 0.25
dropout = 0.5

#读入数据
corpus, word_to_id, id_to_word = ptb.load_data('train')
corpus_val, _, _ = ptb.load_data('val')
corpus_test, _, _ = ptb.load_data('test')
if GPU:
    corpus = to_gpu(corpus)
    corpus_val = to_gpu(corpus_val)
    corpus_test = to_gpu(corpus_test)
vocab_size = len(word_to_id)
xs = corpus[:-1]
ts = corpus[1:]

#设置模型、优化器、训练器
model = BetterRnnlm(vocab_size, wordvec_size, hidden_size, dropout)
optimizer = SGD(lr)
trainer = RnnlmTrainer(model, optimizer)

#开始训练
best_ppl = float('inf') #初始化变量 best_ppl，将其设置为正无穷大
for epoch in range(max_epoch):
    trainer.fit(xs, ts, max_epoch=1, batch_size=batch_size, time_size=time_size, max_grad=max_grad)
    model.reset_state() #第一次重置：训练后、验证评估前
    ppl_val = eval_perplexity(model, corpus_val)
    print('valid perplexity: ', ppl_val)
    if best_ppl > ppl_val:
        best_ppl = ppl_val
        model.save_params()
    else:
        lr /= 4.0
        optimizer.lr = lr
    model.reset_state() #第二次重置：评估后、下一轮训练前
    print('-' * 50)

#基于测试数据进行评价
model.reset_state() #最后重置：训练后、测试评估前
ppl_test = eval_perplexity(model, corpus_test)
print('test perplexity: ', ppl_test)

