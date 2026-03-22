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
    def __init__(self, lr=0.01):
        self.lr = lr

    def update(self, weights: dict, gradients: dict):
        for key in weights.keys():
            weights[key] -= self.lr * gradients[key]
