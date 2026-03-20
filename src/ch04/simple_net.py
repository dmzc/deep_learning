import numpy as np

from ch04.partial_derivative import numerical_gradient
from commons.activation_funtions import softmax
from commons.loss_functions import cross_entropy


class SimpleNet:
    W: np.ndarray = None

    def __init__(self):
        # self.W = np.random.randn(2, 3)
        self.W = np.array(
            [
                [-2.32823748, -0.13351508, 1.83535351],
                [-0.33054251, -1.87962113, 4.11389213],
            ]
        )

    def predict(self, x):
        return np.dot(x, self.W)

    def loss(self, x, t):
        z = self.predict(x)
        y = softmax(z)
        loss = cross_entropy(y, t)
        return loss


if __name__ == "__main__":
    simple_net = SimpleNet()
    # 单个样本值
    x = np.array([0.6, 0.9])
    # 正解标签
    t = np.array([0, 0, 1])
    print("权重矩阵：", simple_net.W)
    print("预测值：", simple_net.predict(x))

    print("损失值", simple_net.loss(x, t))

    # 这个其实就是计算固定x、t之后的损失函数。以数值微分法求导时是直接更改的权重
    # 矩阵，所以这个参数w是没有用的。
    f = lambda w: simple_net.loss(x, t)

    lr = 0.01
    epoch = 100
    for i in range(epoch):
        # 将self.W作为参数传入f，求损失函数对W的偏导，在求导过程中会修改self.W，计算完成后又还原
        dW = numerical_gradient(f, simple_net.W)
        simple_net.W -= lr * dW
        print("第{}轮损失值：{}".format(i, simple_net.loss(x, t)))

        print("第{}轮预测值：{}".format(i, simple_net.predict(x)))
        print("第{}轮softmax预测值：{}".format(i, softmax(simple_net.predict(x))))
    print("最终权重矩阵：", simple_net.W)
