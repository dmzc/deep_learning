from typing import OrderedDict

from commons.layers import AffineLayer, ReluLayer, SoftmaxWithLossLayer
import numpy as np


class TwoLayersNet:

    def __init__(self, input_size, hidden_size, output_size, weight_init_std=0.01):
        params = self.params = {}
        params["W1"] = np.random.randn(input_size, hidden_size)
        params["b1"] = np.zeros(hidden_size)
        params["W2"] = np.random.randn(hidden_size, output_size)
        params["b2"] = np.zeros(output_size)

        # 生成层SS
        layers = self.layers = OrderedDict()
        layers["affine1"] = AffineLayer(params["W1"], params["b1"])
        layers["relu1"] = ReluLayer()
        layers["affine2"] = AffineLayer(params["W2"], params["b2"])
        self.lastLayer = SoftmaxWithLossLayer()

    def predict(self, x):
        for layer in self.layers.values():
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

    def gradient(self, x, t):
        layer_dict = self.layers
        self.loss(x, t)
        dout = 1
        dout = self.lastLayer.backward(dout)
        layers = list(layer_dict.values())
        layers.reverse()
        for layer in layers:
            dout = layer.backward(dout)
        grads = {}
        affine1: AffineLayer = layer_dict["affine1"]
        affine2: AffineLayer = layer_dict["affine2"]
        grads["W1"], grads["b1"], grads["W2"], grads["b2"] = (
            affine1.dW,
            affine1.db,
            affine2.dW,
            affine2.db,
        )
        return grads
