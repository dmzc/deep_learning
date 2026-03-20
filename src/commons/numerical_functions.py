# coding: utf-8
import numpy as np

# 使用数值微分方法求梯度


def _numerical_gradient(f, x):
    """
    计算函数f的导数或偏导数

    f: 目标函数
    x: 一维数组，某个自变量值的集合
    """
    h = 1e-4  # 0.0001
    grad = np.zeros_like(x)
    for idx in range(x.size):
        tmp_val = x[idx]
        x[idx] = float(tmp_val) + h
        fxh1 = f(x)  # f(x+h)

        x[idx] = tmp_val - h
        fxh2 = f(x)  # f(x-h)
        grad[idx] = (fxh1 - fxh2) / (2 * h)

        x[idx] = tmp_val  # 还原值

    return grad


def numerical_gradient_one(f, x):
    """
    求解单变量函数的数值微分导数

    x: 一维数组，多个自变量x对应的导数
    """
    return _numerical_gradient(f, x)


def numerical_gradient_multiple(f, X):
    """
    求解多变量函数的数值微分梯度

    X: 二维数组，第一维，每个维度代表一个自变量，比如X=[X0, X1]，其中X0、X1分别
    是一维数组，代表两个维度的取值。
    """
    grad = np.zeros_like(X)
    for idx, x in enumerate(X):
        grad[idx] = _numerical_gradient(f, x)

    return grad


def numerical_gradient(f, x):
    h = 1e-4  # 0.0001
    grad = np.zeros_like(x)

    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        tmp_val = x[idx]
        x[idx] = float(tmp_val) + h
        fxh1 = f(x)  # f(x+h)

        x[idx] = tmp_val - h
        fxh2 = f(x)  # f(x-h)
        grad[idx] = (fxh1 - fxh2) / (2 * h)

        x[idx] = tmp_val  # 还原值
        it.iternext()

    return grad
