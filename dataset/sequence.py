# coding: utf-8
import sys
sys.path.append('..')
import os
import numpy
from pathlib import Path

id_to_char = {}
char_to_id = {}

def _update_vocab(txt):
    chars = list(txt)
    for i, char in enumerate(chars):
        if char not in char_to_id:
            tmp_id = len(char_to_id)
            char_to_id[char] = tmp_id
            id_to_char[tmp_id] = char

def load_data(file_name='addition.txt', seed=1984):
    file_path = os.path.dirname(os.path.abspath(__file__)) + '\\' + file_name
    # file_path = (Path(__file__).resolve()).parent / file_name #数据文件与当前脚本刚好在同个文件目录下
    if not os.path.exists(file_path):
        print('No file: %s' % file_name)
        return None
    # print(file_path)
    
    questions, answers = [], []

    #'addition.txt'已处理过数据格式，保证同一行的'_'前有7个字符【question】，'_'后有5个字符【包含'_'统计在内，answer】
    for line in open(file_path, 'r'):
        idx = line.find('_')
        questions.append(line[:idx])
        answers.append(line[idx:-1])

    # create vocab dict
    for i in range(len(questions)):
        q, a = questions[i], answers[i]
        _update_vocab(q)
        _update_vocab(a)

    # create numpy array
    x = numpy.zeros((len(questions), len(questions[0])), dtype=int)
    t = numpy.zeros((len(questions), len(answers[0])), dtype=int)

    for i, sentence in enumerate(questions):
        x[i] = [char_to_id[c] for c in list(sentence)]
    for i, sentence in enumerate(answers):
        t[i] = [char_to_id[c] for c in list(sentence)]

    # shuffle
    indices = numpy.arange(len(x))
    if seed is not None:
        numpy.random.seed(seed)
    numpy.random.shuffle(indices)
    x = x[indices]
    t = t[indices]

    # 10% for test set
    split_at = len(x) - len(x) // 10
    (x_train, x_test) = x[:split_at], x[split_at:]
    (t_train, t_test) = t[:split_at], t[split_at:]

    return (x_train, t_train), (x_test, t_test)

#必须先执行load_data，确保char_to_id、id_to_char填充完毕后，再get_vocab
def get_vocab():
    return char_to_id, id_to_char

