import numpy as np

from enum import Enum


# def step_function(x: np.typing.NDArray[np.number]):
#     """
#     阶跃函数
#     """
#     y: np.typing.NDArray[np.bool_] = x > 0
#     return y.astype(np.int32)


def step_function(x: np.typing.NDArray[np.number]):
    """
    阶跃函数
    """
    return np.array(x > 0, dtype=np.int32)


def sigmoid(x: np.typing.NDArray[np.number]):
    """
    sigmoid函数
    """
    return 1 / (1 + np.exp(-x))


def relu(x: np.typing.NDArray[np.number]):
    """
    relu函数
    """
    return np.maximum(0, x)


def softmax(x: np.typing.NDArray[np.number]):
    """
    softmax函数输出层如果是回归问题，一般是激活函数就是恒等函数；如果是分类问
    题，可以加一个softmax函数，将输出转换为概率，概率最大的哪个就是分类结果。

    注意，这里有一个技巧，如果x比较大，比如1000，那么exp(1000)就会非常大，会导致
    计算结果不稳定，所以一般会减去一个常数c，比如max(x)，这样exp(x-c)就不会那么
    大了。（从数学形式可以证明减去常数也不会太大影响）
    """
    # c = np.max(x)
    # exp_x = np.exp(x - c)
    # sum_exp_x = np.sum(exp_x)
    # return exp_x / sum_exp_x
    # TODO：这里的代码，之前不对，不对的代码如上，很弱智的一个错误
    if x.ndim == 2:
        x = x.T
        x = x - np.max(x, axis=0)
        y = np.exp(x) / np.sum(np.exp(x), axis=0)
        return y.T

    x = x - np.max(x)  # 溢出对策
    return np.exp(x) / np.sum(np.exp(x))


def tanh(x: np.typing.NDArray[np.number]):
    return np.tanh(x)
