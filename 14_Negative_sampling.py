import numpy as np

number1 = np.random.choice(10)
number2 = np.random.choice(10)
print(number1, number2)

words = ['you', 'say', 'goodbye', 'I', 'hello', '.']
word1 = np.random.choice(words)
word2 = np.random.choice(words)
print(word1, word2)

#有放回采样3次
word3 = np.random.choice(words, size=3)
print(word3)

#无放回采样3次
word4 = np.random.choice(words, size=3, replace=False)
print(word4)

#基于概率分布进行采样1次
p = [0.5, 0.1, 0.05, 0.2, 0.05, 0.1]
word5 = np.random.choice(words, p=p)
print(word5)