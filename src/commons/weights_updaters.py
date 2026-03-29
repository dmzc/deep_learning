# 权重优化器

import numpy as np

from abc import abstractmethod, ABC


class IWeightUpdater(ABC):
    @abstractmethod
    def update(self, weights: dict, gradients: dict):
        """
        更新权重

        Parameters
        ----------
        weights : dict
            权重字典
        gradients : dict
            梯度字典
        """
        pass


"""
    随机梯度下降法
    
    因为训练时普遍都是小批次，所以一次训练时只是全体样本的一部分，所以此时得到的梯度是随机。
"""


class SGDWeightUpdater(IWeightUpdater):
    lr: float
    """
    随机梯度优化器

    Parameters
    ----------
    lr : float, optional
        学习率, by default 0.01
    """

    def __init__(self, lr=0.01):
        self.lr = lr

    def update(self, weights: dict, gradients: dict):
        for key in weights.keys():
            weights[key] -= self.lr * gradients[key]


class MomentumWeightUpdater(IWeightUpdater):
    """
    动量优化器

    Parameters
    ----------
    lr : float, optional
        学习率, by default 0.01
    momentum : float, optional
        动量, by default 0.9
    """

    lr: float  # 学习率
    momentum: float  # 动量

    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.v = None  # 动量向量

    def update(self, weights: dict, gradients: dict):
        if self.v is None:
            self.v = {}
            for key in weights.keys():
                self.v[key] = np.zeros_like(weights[key])
        for key in weights.keys():
            self.v[key] = self.momentum * self.v[key] - self.lr * gradients[key]
            weights[key] += self.v[key]


class AdaGradWeightUpdater(IWeightUpdater):

    def __init__(self, lr=0.01):
        self.lr = lr
        self.h = None

    def update(self, weights, gradients):
        if self.h is None:
            self.h = {}
            for key in weights.keys():
                self.h[key] = np.zeros_like(weights[key])
        for key in weights.keys():
            self.h[key] += gradients[key] ** 2
            weights[key] -= self.lr * gradients[key] / (np.sqrt(self.h[key]) + 1e-7)


# todo:公式还没仔细推导理解
class AdamWeightUpdater(IWeightUpdater):

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.iter = 0
        self.m = None
        self.v = None

    def update(self, weights, gradients):
        if self.m is None:
            self.m, self.v = {}, {}
            for key, val in weights.items():
                self.m[key] = np.zeros_like(val)
                self.v[key] = np.zeros_like(val)

        self.iter += 1
        lr_t = (
            self.lr
            * np.sqrt(1.0 - self.beta2**self.iter)
            / (1.0 - self.beta1**self.iter)
        )

        for key in weights.keys():
            self.m[key] += (1 - self.beta1) * (gradients[key] - self.m[key])
            self.v[key] += (1 - self.beta2) * (gradients[key] ** 2 - self.v[key])
            weights[key] -= lr_t * self.m[key] / (np.sqrt(self.v[key]) + 1e-7)


# todo:公式还没仔细推导理解
class NesterovWeightUpdater(IWeightUpdater):

    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.v = None

    def update(self, params, grads):
        if self.v is None:
            self.v = {}
            for key, val in params.items():
                self.v[key] = np.zeros_like(val)

        for key in params.keys():
            self.v[key] *= self.momentum
            self.v[key] -= self.lr * grads[key]
            params[key] += self.momentum * self.momentum * self.v[key]
            params[key] -= (1 + self.momentum) * self.lr * grads[key]
