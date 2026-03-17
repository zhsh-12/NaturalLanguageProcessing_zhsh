# coding: utf-8
import os
try:
    import urllib.request
except ImportError:
    raise ImportError('Use Python3!')
import pickle
import numpy as np


# 所有数据文件统一存放在项目根目录下的 ptb 文件夹中
ptb_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'ptb')

url_base = 'https://raw.githubusercontent.com/tomsercu/lstm/master/data/'
key_file = {
    'train': 'ptb.train.txt',
    'test': 'ptb.test.txt',
    'valid': 'ptb.valid.txt'
}
save_file = {
    'train': 'ptb.train.npy',
    'test': 'ptb.test.npy',
    'valid': 'ptb.valid.npy'
}
vocab_file = 'ptb.vocab.pkl'


def _download(file_name):
    """下载文件到 ptb 目录（如果不存在）"""
    file_path = os.path.join(ptb_dir, file_name)
    if os.path.exists(file_path):
        return

    # 确保目录存在
    os.makedirs(ptb_dir, exist_ok=True)

    print('Downloading ' + file_name + ' ... ')

    try:
        urllib.request.urlretrieve(url_base + file_name, file_path)
    except urllib.error.URLError:
        import ssl
        ssl._create_default_https_context = ssl._create_unverified_context
        urllib.request.urlretrieve(url_base + file_name, file_path)

    print('Done')


def load_vocab():
    """加载或生成词汇表，所有文件均在 ptb 目录下操作"""
    vocab_path = os.path.join(ptb_dir, vocab_file)

    # 如果词汇文件已存在，直接加载
    if os.path.exists(vocab_path):
        with open(vocab_path, 'rb') as f:
            word_to_id, id_to_word = pickle.load(f)
        return word_to_id, id_to_word

    # 否则从训练数据生成词汇表
    train_file = key_file['train']
    train_path = os.path.join(ptb_dir, train_file)

    # 如果训练文件不存在，先下载
    if not os.path.exists(train_path):
        _download(train_file)

    # 读取训练文件，构建词汇表
    with open(train_path, 'r') as f:
        words = f.read().replace('\n', '<eos>').strip().split()

    word_to_id = {}
    id_to_word = {}
    for word in words:
        if word not in word_to_id:
            wid = len(word_to_id)
            word_to_id[word] = wid
            id_to_word[wid] = word

    # 保存词汇表到 ptb 目录
    with open(vocab_path, 'wb') as f:
        pickle.dump((word_to_id, id_to_word), f)

    return word_to_id, id_to_word


def load_data(data_type='train'):
    """
    加载指定类型的数据（train/test/valid）
    返回值: (corpus, word_to_id, id_to_word)
    """
    if data_type == 'val': data_type = 'valid'

    save_path = os.path.join(ptb_dir, save_file[data_type])
    word_to_id, id_to_word = load_vocab()

    # 如果预处理后的npy文件已存在，直接加载
    if os.path.exists(save_path):
        corpus = np.load(save_path)
        return corpus, word_to_id, id_to_word

    # 否则从原始文本文件生成并保存
    txt_file = key_file[data_type]
    txt_path = os.path.join(ptb_dir, txt_file)

    # 如果原始文件不存在，下载
    if not os.path.exists(txt_path):
        _download(txt_file)

    # 读取原始文件
    with open(txt_path, 'r') as f:
        words = f.read().replace('\n', '<eos>').strip().split()

    corpus = np.array([word_to_id[w] for w in words])

    # 保存npy文件到 ptb 目录
    np.save(save_path, corpus)
    return corpus, word_to_id, id_to_word


if __name__ == '__main__':
    for dtype in ('train', 'val', 'test'):
        corpus, w2i, i2w = load_data(dtype)
        print(f"{dtype}: {len(corpus)} tokens, vocab size {len(w2i)}")