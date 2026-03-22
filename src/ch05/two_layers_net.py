from typing import OrderedDict

import time as time

from commons.layers import AffineLayer, ILayer, ReluLayer, SoftmaxWithLossLayer
import numpy as np

from commons.weights_updaters import IWeightUpdater, SGDWeightUpdater


class TwoLayersNet:

    weights: dict[str, np.ndarray]

    ss_layers: OrderedDict[str, ILayer]

    lastLayer: SoftmaxWithLossLayer

    weight_updater: IWeightUpdater

    def __init__(
        self,
        input_size,
        hidden_size,
        output_size,
        weight_init_std=0.01,
        init_learning_rate=0.1,
    ):
        weights = self.weights = {}
        weights["W1"] = np.random.randn(input_size, hidden_size)
        weights["b1"] = np.zeros(hidden_size)
        weights["W2"] = np.random.randn(hidden_size, output_size)
        weights["b2"] = np.zeros(output_size)

        # 生成层序列
        layers = self.ss_layers = OrderedDict()
        layers["affine1"] = AffineLayer(weights["W1"], weights["b1"])
        layers["relu1"] = ReluLayer()
        layers["affine2"] = AffineLayer(weights["W2"], weights["b2"])
        self.lastLayer = SoftmaxWithLossLayer()
        self.weight_updater = SGDWeightUpdater(init_learning_rate)

    def predict(self, x):
        layers: OrderedDict[str, ILayer] = self.ss_layers
        for layer in layers.values():
            x = layer.forward(x)
        # 预测时没必要softmax-loss，取分数最高的即可
        return x

    def loss(self, x, t):
        y = self.predict(x)
        return self.lastLayer.forward(y, t)

    def accuracy(self, x, t):
        y = self.predict(x)
        y = np.argmax(y, axis=1)
        if t.ndim != 1:
            t = np.argmax(t, axis=1)
        return np.sum(y == t) / float(x.shape[0])

    def _gradient(self, x, t):
        layer_dict: OrderedDict[str, ILayer] = self.ss_layers
        self.loss(x, t)
        dout = 1
        dout = self.lastLayer.backward(dout)
        layer_list = list(layer_dict.values())
        layer_list.reverse()
        for layer in layer_list:
            dout = layer.backward(dout)
        grads = {}
        affine1 = layer_dict["affine1"]
        affine2 = layer_dict["affine2"]
        grads["W1"], grads["b1"], grads["W2"], grads["b2"] = (
            affine1.weight_gradients,
            affine1.bias_gradients,
            affine2.weight_gradients,
            affine2.bias_gradients,
        )
        return grads

    def update_weights(self, x, t) -> None:
        start_time = time.time()
        gradients = self._gradient(x, t)
        print(f"反向传播计算梯度耗时: {time.time() - start_time:.6f}秒")
        self.weight_updater.update(self.weights, gradients)
