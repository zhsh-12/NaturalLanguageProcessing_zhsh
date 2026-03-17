from dataset import ptb
from package.rnnlm import Rnnlm
from package.better_rnnlm import BetterRnnlm
from package.util import eval_perplexity

if __name__ == '__main__':
    # model = Rnnlm()
    model = BetterRnnlm()
    #读取训练完的参数
    model.load_params()
    model.reset_state()
    #使用测试数据评价模型的困惑度
    corpus_test, _, _ = ptb.load_data('test')
    ppl_test = eval_perplexity(model, corpus_test)
    print('test perplexity: ', ppl_test)
   



