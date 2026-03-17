import numpy as np
a = np.random.randn(3)
print(a) #[ 0.43501249 -0.05668003  0.81744026]
print(a.dtype) #默认：float64

b = np.random.randn(3).astype('f') #相当于：b = np.random.randn(3).astype(np.float32)
print(b) #[-0.88469285 -0.01664682  0.96159375]
print(b.dtype)#更改为：float32

c = np.random.randn(3).astype(np.float16)
print(c) #[0.05783 0.3662  0.5605 ]
print(c.dtype)#更改为：float16