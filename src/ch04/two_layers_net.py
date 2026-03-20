import numpy as np
import time

from ch04.partial_derivative import numerical_gradient
from commons.activation_funtions import sigmoid, softmax
from commons.gradient_functions import sigmoid_grad
from commons.loss_functions import cross_entropy


class TwoLayersNet:
    params: dict = {}

    def __init__(self, input_size, hiden_size, output_size, weight_init_std=1):
        self.params["W1"] = weight_init_std * np.random.randn(input_size, hiden_size)
        self.params["b1"] = np.zeros(hiden_size)
        self.params["W2"] = weight_init_std * np.random.randn(hiden_size, output_size)
        self.params["b2"] = np.zeros(output_size)

    def predict(self, x):
        W1, b1, W2, b2 = (
            self.params["W1"],
            self.params["b1"],
            self.params["W2"],
            self.params["b2"],
        )
        a1 = np.dot(x, W1) + b1
        z1 = sigmoid(a1)
        a2 = np.dot(z1, W2) + b2
        y = softmax(a2)
        return y

    def loss(self, x, t):
        y = self.predict(x)
        return cross_entropy(y, t)

    def accuracy(self, x, t):
        y = self.predict(x)
        y = np.argmax(y, axis=1)
        t = np.argmax(t, axis=1)
        accuracy = np.sum(y == t) / float(x.shape[0])
        return accuracy

    def gradient(self, x, t):
        """
        数值微分法求梯度
        """
        loss_W = lambda W: self.loss(x, t)

        total_start_time = time.time()

        start_time = time.time()
        dW = numerical_gradient(loss_W, self.params["W1"])
        print(f"W1梯度计算耗时: {time.time() - start_time:.6f}秒")

        start_time = time.time()
        db = numerical_gradient(loss_W, self.params["b1"])
        print(f"b1梯度计算耗时: {time.time() - start_time:.6f}秒")

        start_time = time.time()
        dW2 = numerical_gradient(loss_W, self.params["W2"])
        print(f"W2梯度计算耗时: {time.time() - start_time:.6f}秒")

        start_time = time.time()
        db2 = numerical_gradient(loss_W, self.params["b2"])
        print(f"b2梯度计算耗时: {time.time() - start_time:.6f}秒")

        print(f"计算一次权重梯度耗时: {time.time() - total_start_time:.6f}秒")
        return {"W1": dW, "b1": db, "W2": dW2, "b2": db2}

    def gradient1(self, x, t):
        W1, W2 = self.params["W1"], self.params["W2"]
        b1, b2 = self.params["b1"], self.params["b2"]
        grads = {}

        batch_num = x.shape[0]

        # forward
        a1 = np.dot(x, W1) + b1
        z1 = sigmoid(a1)
        a2 = np.dot(z1, W2) + b2
        y = softmax(a2)

        # backward
        dy = (y - t) / batch_num
        grads["W2"] = np.dot(z1.T, dy)
        grads["b2"] = np.sum(dy, axis=0)

        da1 = np.dot(dy, W2.T)
        dz1 = sigmoid_grad(a1) * da1
        grads["W1"] = np.dot(x.T, dz1)
        grads["b1"] = np.sum(dz1, axis=0)
        return grads


if __name__ == "__main__":
    net = TwoLayersNet(784, 100, 10, 0.01)
    x = np.random.rand(100, 784)  # 100个样本，每个样本784个特征
    t = np.random.rand(100, 10)  # 100个样本的正解标签

    # 测试计时功能
    print("开始计算梯度...")
    grads = net.gradient(x, t)
    print("梯度计算完成")
