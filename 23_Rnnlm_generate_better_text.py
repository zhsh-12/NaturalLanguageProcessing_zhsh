from dataset import ptb
from package.np import *
from package.rnnlm_gen import BetterRnnlmGen

#读入数据
corpus, word_to_id, id_to_word = ptb.load_data('train')
vocab_size = len(word_to_id)
corpus_size = len(corpus)
#设置模型，加载已学习好的参数
model = BetterRnnlmGen()
model.load_params('BetterRnnlm.pkl')
#设定start单词和skip单词
start_word = 'you'
start_id = word_to_id[start_word]
skip_words = ['N', '<unk>', '$']
skip_ids = [word_to_id[w] for w in skip_words]
#文本生成
word_ids = model.generate(start_id, skip_ids)
txt = ' '.join([id_to_word[i] for i in word_ids])
txt = txt.replace(' <eos>', '.\n')
print(txt)
print('-' * 50)

#重置模型状态，进行第二次文本生成
model.reset_state()

start_words = 'the meaning of life is'
start_ids = [word_to_id[w] for w in start_words.split(' ')]
for x in start_ids[:-1]:
    x = np.array(x).reshape(1, 1)
    model.predict(x) #按顺序输入前4个单词ID， 正向传播，目的是让LSTM层记住这些单词的信息
word_ids = model.generate(start_ids[-1], skip_ids) #最后一个单词ID作为start单词
word_ids = start_ids[:-1] + word_ids #将前4个单词ID，与生成单词ID组合
txt = ' '.join([id_to_word[i] for i in word_ids])
txt = txt.replace(' <eos>', '.\n')
print('-' * 50)
print(txt)


   
    








