import numpy as np

#repeat node
D, N = 8, 7
#正向传播
x = np.random.randn(1, D) #长度为D的数组
y = np.repeat(x, N, axis=0) #复制N次数组x，指定沿哪个轴复制:(N, D)
# print(y)
#反向传播计算总和
dy = np.random.randn(N, D)
dx = np.sum(dy, axis=0, keepdims=True)#指定对哪个轴求和，指定keepdims以维持原来的维数(1,D)
# print(dx)

#sum node
D, N = 8, 7
#正向传播
x = np.random.randn(N, D) #(N, D)
y = np.sum(x, axis=0, keepdims=True) #求和，维持原来维数：(1, D)
# print(y)
#反向传播
dy = np.random.randn(1, D) 
dx = np.repeat(dy, N, axis=0) #复制N次数组dx，指定沿哪个轴复制：(N, D)
# print(dx)

#matmul node
class MatMul:
    def __init__(self, W):
        self.params = [W]
        self.grads = [np.zeros_like(W)]
        self.x = None
    def forward(self, x):
        W, = self.params
        out = np.dot(x, W)
        self.x = x
        return out
    def backward(self, dout):
        W, = self.params
        dx = np.dot(dout, W.T)
        dW = np.dot(self.x.T, dout)
        self.grads[0][...] = dW #使用了省略号，可以固定numpy数组的内存地址，覆盖numpy数组的元素
        return dx

import cupy
print("CuPy version:", cupy.__version__)
try:
    print("CUDA runtime version:", cupy.cuda.runtime.runtimeGetVersion())
    print("CuPy CUDA support OK")
except Exception as e:
    print("CuPy CUDA support failed:", e)