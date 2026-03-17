import numpy as np
import matplotlib.pyplot as plt
from dataset import spiral
from package.two_layer_net import TwoLayerNet
from package.optimizer import SGD
from package.trainer import Trainer

#导入数据
x, t = spiral.load_data()
print(x.shape) # (300, 2)
print(t.shape) # (300, 3)

#设定超参数
hidden_size = 10
learning_rate = 1 #本例子改变学习率，影响损失下降速率
max_epoch = 300
batch_size = 30
eval_interval = 10


#确定模型、优化器、训练类
model = TwoLayerNet(input_size=x.shape[1], hidden_size=hidden_size, output_size=t.shape[1])
optimizer = SGD(lr=learning_rate)
trainer = Trainer(model, optimizer)

#进行训练
trainer.fit(x, t, max_epoch=max_epoch, batch_size=batch_size, eval_interval=eval_interval)

#绘制学习结果
trainer.plot()


# 绘制决策边界
h = 0.001
x_min, x_max = x[:, 0].min() - .1, x[:, 0].max() + .1
y_min, y_max = x[:, 1].min() - .1, x[:, 1].max() + .1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
X = np.c_[xx.ravel(), yy.ravel()]
score = model.predict(X)
predict_cls = np.argmax(score, axis=1)
Z = predict_cls.reshape(xx.shape)
plt.contourf(xx, yy, Z)
plt.axis('off')

# 绘制数据点
x, t = spiral.load_data()
N = 100
CLS_NUM = 3
markers = ['o', 'x', '^']
for i in range(CLS_NUM):
    plt.scatter(x[i*N:(i+1)*N, 0], x[i*N:(i+1)*N, 1], s=40, marker=markers[i])
plt.show()


