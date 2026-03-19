# 梯度下降法 + 数值微分方法求梯度，实际中并不用，因为当网络结构比较复杂时，前向
# 传播太耗费性能，只用作验证
import numpy as np
import matplotlib.pyplot as plt

from ch04.partial_derivative import numerical_gradient


def dest_function(x):
    # x0**2+x1**2
    return np.sum(x**2)


def gradient_descent(f, init_x, lr=0.01, epoch=100):
    """
    数值微分法求梯度
    f -- 函数
    init_x -- 自变量初始值
    lr -- 学习率
    epoch -- 迭代轮数
    """
    x = init_x
    x_history = []
    for i in range(epoch):
        x_history.append(x.copy())
        grad = numerical_gradient(f, x)
        x -= lr * grad
    return x, np.array(x_history)


if __name__ == "main":
    pass
