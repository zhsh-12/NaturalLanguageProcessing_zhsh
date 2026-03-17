import numpy as np
import matplotlib.pyplot as plt
from dataset import sequence
from package.attention_seq2seq import AttentionSeq2seq
from package.seq2seq import Seq2seq
from package.peeky_seq2seq import PeekySeq2seq
from package.optimizer import Adam
from package.trainer import Trainer
from package.util import eval_seq2seq

#读入数据
(x_train, t_train), (x_test, t_test) = sequence.load_data('date.txt')
char_to_id, id_to_char = sequence.get_vocab()

#反转输入
is_reverse = True
if is_reverse:
    x_train, x_test = x_train[:, ::-1], x_test[:, ::-1]

#设定超参数
vocab_size = len(char_to_id)
wordvec_size = 16
hidden_size = 256
batch_size = 128
max_epoch = 10
max_grad = 5.0

#设置模型、优化器、训练器
model = AttentionSeq2seq(vocab_size, wordvec_size, hidden_size)
# model = Seq2seq(vocab_size, wordvec_size, hidden_size)
# model = PeekySeq2seq(vocab_size, wordvec_size, hidden_size)
optimizer = Adam()
trainer = Trainer(model, optimizer)

#设置模型评估指标：正确率
acc_list = []
for epoch in range(max_epoch):
    trainer.fit(x_train, t_train, max_epoch=1,batch_size=batch_size, max_grad=max_grad)
    correct_num = 0
    for i in range(len(x_test)):
        question, correct = x_test[[i]], t_test[[i]]
        verbose = i < 10 #每轮学习后，只显示最初的10份测试数据
        correct_num += eval_seq2seq(model, question, correct,id_to_char, verbos=False, is_reserve=is_reverse)
    acc = float(correct_num) / len(x_test)
    acc_list.append(acc)
    print('test acc %.3f%%' % (acc * 100))
model.save_params()

# 绘制图形
x = np.arange(len(acc_list))
plt.plot(x+1, acc_list, marker='o')
plt.xlabel('epochs')
plt.ylabel('accuracy')
plt.ylim(-0.05, 1.05)
plt.show()


