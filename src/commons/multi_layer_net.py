# 多层神经网络

import numpy as np

from enum import Enum

from typing import OrderedDict

from commons.layers import (
    ILayer,
    AffineLayer,
    ReluLayer,
    SigmodLayer,
    BatchNormalizationLayer,
    DropoutLayer,
    SoftmaxWithLossLayer,
)

from commons.activate_strategy import ActivationStrategy, WeightInitStrategy


class Prefixs(Enum):
    """
    神经网络中用到的变量的前缀
    """

    AFFNINE = "Affine"  # 仿射层
    ACTIVATION = "Activaion"  # 激活层
    DROPOUT = "Dropout"  # Dropout层
    BATCHNORAM = "BatchNorm"  # BatchNorm层
    GAMMA = "Gamma"  # BatchNorm层参数
    BETA = "Beta"  # BatchNorm层参数
    WEIGHT = "W"  # 权重
    BIAS = "b"  # 偏置


class MultiLayerNet:

    _input_nerous: int  # 输入层神经元数量
    _hidden_nreous: tuple[int]  # 隐藏层神经元数量，数组一列代表一层的神经元数量
    _output_nerous: int  # 输出层神经元数量
    _activate_strategy: ActivationStrategy  # 激活函数策略
    _weight_init_strategy: WeightInitStrategy  # 权重初始化策略
    _weight_decay_lambda: float  # 权重衰减参数
    _use_dropout: bool  # 是否使用dropout
    _dropout_ratio: float  # dropout比例
    _use_batchnorm: bool  # 是否使用batch normalization
    _weights: dict[str, np.ndarray]  # 权重参数
    _layers: OrderedDict[str, ILayer]
    _last_layer: ILayer
    _hidden_nreous_size: int

    def __init__(
        self,
        # 输入层神经元数量
        input_nerous: int,
        # 隐藏层神经元数量，数组一列代表一层的神经元数量
        hidden_nreous: tuple[int],
        # 输出层神经元数量
        output_nerous: int,
        # 权重初始化策略
        weight_init_strategy: WeightInitStrategy | int = WeightInitStrategy.HE,
        # 激活函数策略
        activate_strategy: ActivationStrategy = ActivationStrategy.RELU,
        # 权重衰减参数
        weight_decay_lambda=0,
        # 是否使用dropout
        use_dropout=False,
        # dropout比例
        dropout_ratio=0.5,
        # 是否使用batch normalization
        use_batchnorm=False,
    ):
        self._input_nerous = input_nerous
        self._hidden_nreous = hidden_nreous
        self._output_nerous = output_nerous
        self._activate_strategy = activate_strategy
        self._weight_init_strategy = weight_init_strategy
        self._weight_decay_lambda = weight_decay_lambda
        self._use_dropout = use_dropout
        self._dropout_ratio = dropout_ratio
        self._use_batchnorm = use_batchnorm
        self._weights = {}
        self._layers = OrderedDict()
        self._last_layer = None
        self._hidden_nreous_size = len(self._hidden_nreous)

        self._init_weights()
        self._init_layers()

    def _init_weights(self):
        layers = (self._input_nerous, *self._hidden_nreous, self._output_nerous)
        weights = self._weights
        for index in range(1, len(layers)):
            _weight_init_strategy = self._weight_init_strategy
            scale: float = None
            if isinstance(_weight_init_strategy, int):
                scale = _weight_init_strategy
            elif _weight_init_strategy == WeightInitStrategy.HE:
                scale = np.sqrt(2.0 / layers[index - 1])
            elif _weight_init_strategy == WeightInitStrategy.XAVIER:
                scale = np.sqrt(1.0 / layers[index - 1])
            weights[f"{Prefixs.WEIGHT.value}{index}"] = scale * np.random.randn(
                layers[index - 1], layers[index]
            )
            weights[f"{Prefixs.BIAS.value}{index}"] = np.zeros(layers[index])

    def _init_layers(self):
        _layers = self._layers
        _weights = self._weights
        _hidden_nreous = self._hidden_nreous
        size = len(_hidden_nreous) + 1
        # range 1,3，最后产生的元素包含1，不包含3
        for index in range(1, size):
            self._add_affine_layer(index)
            if self._use_batchnorm:
                nreous_size = _hidden_nreous[index - 1]
                gamma = np.ones(nreous_size)
                beta = np.zeros(nreous_size)
                _weights[f"{Prefixs.GAMMA.value}{index}"] = gamma
                _weights[f"{Prefixs.BETA.value}{index}"] = beta
                _layers[f"{Prefixs.BATCHNORAM.value}{index}"] = BatchNormalizationLayer(
                    gamma, beta
                )
            self._add_actication_layer(index)
            if self._use_dropout:
                _layers[f"{Prefixs.DROPOUT.value}{index}"] = DropoutLayer(
                    self._dropout_ratio
                )
        self._add_affine_layer(size)
        self._last_layer = SoftmaxWithLossLayer()

    def _add_actication_layer(self, index):
        _layers = self._layers
        key = f"{Prefixs.ACTIVATION.value}{index}"
        match self._activate_strategy:
            case ActivationStrategy.RELU:
                _layers[key] = ReluLayer()
            case ActivationStrategy.SIGMOID:
                _layers = SigmodLayer()

    def _add_affine_layer(self, index) -> ILayer:
        self._layers[f"{Prefixs.AFFNINE.value}{index}"] = AffineLayer(
            self._weights[f"{Prefixs.WEIGHT.value}{index}"],
            self._weights[f"{Prefixs.BIAS.value}{index}"],
        )

    def predict(self, x, train_flag=False) -> np.ndarray:
        for layer in self._layers.values():
            x = layer.forward(x, train_flag)
        return x

    def loss(self, x, t, train_flag=False):
        y = self.predict(x, train_flag)
        weight_decay = 0
        for index in range(1, len(self._hidden_nreous) + 2):
            W = self._weights[f"{Prefixs.WEIGHT.value}{index}"]
            weight_decay += 0.5 * self._weight_decay_lambda * np.sum(W**2)
        return self._last_layer.forward(y, t) + weight_decay

    def accuracy(self, x, t):
        y = self.predict(x)
        y = np.argmax(y, axis=1)
        if t.ndim != 1:
            t = np.argmax(t, axis=1)
        return np.sum(y == t) / float(x.shape[0])

    def gradient(self, x, t):
        self.loss(x, t, train_flag=True)
        dout = self._last_layer.backward()
        layers = list(self._layers.values())
        layers.reverse()
        for layer in layers:
            dout = layer.backward(dout)
        grads = {}

        for index in range(1, len(self._hidden_nreous) + 2):
            affine: AffineLayer = self._layers[f"{Prefixs.AFFNINE.value}{index}"]
            weight_key = f"{Prefixs.WEIGHT.value}{index}"
            grads[weight_key] = (
                affine.weight_gradients
                + self._weight_decay_lambda * self._weights[weight_key]
            )
            grads[f"{Prefixs.BIAS.value}{index}"] = affine.bias_gradients
            if self._use_batchnorm and index != len(self._hidden_nreous) + 1:
                batch_norm: BatchNormalizationLayer = self._layers[
                    f"{Prefixs.BATCHNORAM.value}{index}"
                ]
                gamma_key = f"{Prefixs.GAMMA.value}{index}"
                beta_key = f"{Prefixs.BETA.value}{index}"
                grads[gamma_key] = batch_norm.dgamma
                grads[beta_key] = batch_norm.dbeta
        return grads
