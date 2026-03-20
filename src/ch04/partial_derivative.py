# coding: utf-8
# cf.http://d.hatena.ne.jp/white_wheels/20100327/p3
# 数值差分求偏导

import numpy as np
import time as time
import matplotlib.pyplot as plt


def _numerical_gradient_no_batch(f, x):
    h = 1e-4  # 0.0001
    grad = np.zeros_like(x)

    for idx in range(x.size):
        tmp_val = x[idx]
        x[idx] = float(tmp_val) + h
        start_time=time.time()
        fxh1 = f(x)  # f(x+h)
        print(f"前向传播一次耗时: {time.time() - start_time:.6f}秒")
        x[idx] = tmp_val - h
        fxh2 = f(x)  # f(x-h)
        grad[idx] = (fxh1 - fxh2) / (2 * h)

        x[idx] = tmp_val  # 还原值

    return grad


def numerical_gradient(f, X):
    """
    X为一维数组，代表一起求一个点的梯度，数组元素依次为x0,x1,...，返回和输入等长
    的数组，代表各个分量的偏导
    """
    if X.ndim == 1:
        return _numerical_gradient_no_batch(f, X)
    else:
        grad = np.zeros_like(X)
        # 如果是二维数组，则遍历二维数组，二维数组每一项都是一个维度的值
        # [X0, X1]，其中X0、X1分别是一维数组，代表两个维度的取值，
        # 求x0偏导数时，x1是常量，取什么值都不重要，在中值差分时都会被减掉
        for idx, x in enumerate(X):
            start_time = time.time()
            grad[idx] = _numerical_gradient_no_batch(f, x)
            # print(f"计算一行矩阵{x.shape}的梯度: {time.time() - start_time:.6f}秒")  0.2s

        return grad


def dest_function(x):
    if x.ndim == 1:
        return np.sum(x**2)
    else:
        return np.sum(x**2, axis=1)


def tangent_line(f, x):
    d = numerical_gradient(f, x)
    print(d)
    y = f(x) - d * x
    return lambda t: d * t + y


if __name__ == "__main__":
    x0 = np.arange(-2, 2.5, 0.1)
    x1 = np.arange(-2, 2.5, 0.25)
    # x0按行重复得到矩阵X,x1按列重复得到矩阵Y
    X, Y = np.meshgrid(x0, x1)
    X = X.flatten()
    Y = Y.flatten()
    grad = numerical_gradient(dest_function, np.array([X, Y]))

    plt.figure()
    plt.quiver(X, Y, -grad[0], -grad[1], angles="xy", color="#666666")
    plt.xlim([-2, 2])
    plt.ylim([-2, 2])
    plt.xlabel("x0")
    plt.ylabel("x1")
    plt.grid()
    plt.legend()
    plt.draw()
    plt.show()
