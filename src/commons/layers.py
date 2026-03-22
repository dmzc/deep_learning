import numpy as np

from abc import abstractmethod, ABC
from commons.activation_funtions import softmax
from commons.loss_functions import cross_entropy


class ILayer(ABC):

    # 权重梯度,仅作类型声明
    weight_gradients: np.ndarray

    # 偏置梯度，仅作类型声明
    bias_gradients: np.ndarray

    @abstractmethod
    def forward(self, x: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def backward(self, dout: np.ndarray | float) -> np.ndarray: ...


"""
    relu层
"""


class ReluLayer(ILayer):
    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = x <= 0
        out = x.copy()
        out[self.mask] = 0
        return out

    def backward(self, dout):
        dout[self.mask] = 0
        dx = dout
        return dx


"""
    sigmod层
"""


class SigmodLayer(ILayer):

    def __init__(self):
        self.out = None

    def forward(self, x):
        out = 1 / (1 + np.exp(-x))
        self.out = out
        return out

    def backward(self, dout):
        dx = dout * (1.0 - self.out) * self.out
        return dx


"""
    仿射层
"""


class AffineLayer(ILayer):
    def __init__(self, W, b):
        self.W = W
        self.b = b
        self.x = None
        self.weight_gradients = None
        self.bias_gradients = None
        self.original_x_shape = None

    def forward(self, x):
        self.original_x_shape = x.shape
        # 将卷积层的高位数据转换为二维数据
        x = x.reshape(x.shape[0], -1)
        self.x = x
        out = np.dot(x, self.W) + self.b
        return out

    def backward(self, dout):
        dx = np.dot(dout, self.W.T)
        self.weight_gradients = np.dot(self.x.T, dout)
        self.bias_gradients = np.sum(dout, axis=0)
        # 返回的dx是要继续向前传播的，因为上一层通这一层的关联，就是这个输入x所
        # 以要把这个dx也转换为卷积层的高位数据,*在这里是将元组解包，比如将
        # (100,784)的矩阵还原为(100,1,28,28)的张量
        dx = dx.reshape(*self.original_x_shape)
        return dx


class SoftmaxWithLossLayer(ILayer):
    def __init__(self):
        self.loss = None
        self.y = None
        self.t = None

    def forward(self, x, t):
        self.t = t
        self.y = softmax(x)
        self.loss = cross_entropy(self.y, self.t)
        return self.loss

    def backward(self, dout=1):
        batch_size = self.t.shape[0]
        if self.t.size == self.y.size:  # t=[[1, 0, 0], [0, 1, 0], [0, 0 ,1]]
            # 最后交叉熵损失层是把所有类别的损失都加起来，反向传播求导求的是这一整批
            dx = (self.y - self.t) / batch_size
        else:  # t=[0, 1, 2]
            dx = self.y.copy()
            # 这里减1是因为把索引数组转换为独热标签矩阵
            dx[np.arange(batch_size), self.t] -= 1
            dx = dx / batch_size
        # 的损失对输出的导数，所以要取平均梯度往前传播
        return dx
