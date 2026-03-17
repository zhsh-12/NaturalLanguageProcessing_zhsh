import numpy as np
from package.functions import softmax
from package.rnnlm import Rnnlm
from package.better_rnnlm import BetterRnnlm

class RnnlmGen(Rnnlm):
    def generate(self, start_id, skip_ids=None, sample_size=100): #第1个单词ID， 单词ID列表指定的单词不被采样，要采样的单词数量
        word_ids = [start_id] 
        x = start_id
        while len(word_ids) < sample_size:
            x = np.array(x).reshape((1, 1))
            score = self.predict(x) #输出各个单词的得分
            p = softmax(score.flatten()) #用softmax函数对得分进行正规化，获得概率分布[cupy数组，必须显式转换为numpy数组]
            sampled = np.random.choice(len(p), size=1, p=p.get()) #根据上述概率分布采样下一个单词
            if (skip_ids is None) or (sampled not in skip_ids):
                x = sampled[0]
                word_ids.append(int(x))#这里sampled是一维数组，int()方法只能转换0维数组，因此需要提取第一个元素作为x
        return word_ids
    def get_state(self):
        return self.lstm_layer.h, self.lstm_layer.c
    def set_state(self, state):
        self.lstm_layer.set_state(*state)

class BetterRnnlmGen(BetterRnnlm):
    def generate(self, start_id, skip_ids=None, sample_size=100):
        word_ids = [start_id]
        x = start_id
        while len(word_ids) < sample_size:
            x = np.array(x).reshape((1, 1))
            score = self.predict(x).flatten()
            p = softmax(score).flatten()
            sampled = np.random.choice(len(p), size=1, p=p.get())
            if (skip_ids is None) or (sampled not in skip_ids):
                x = sampled[0]
                word_ids.append(int(x))
        return word_ids
    def get_state(self):
        states = []
        for layer in self.lstm_layers:
            states.append((layer.h, layer.c))
        return states
    def set_state(self, states):
        for layer, state in zip(self.lstm_layers, states):
            layer.set_state(*state)




