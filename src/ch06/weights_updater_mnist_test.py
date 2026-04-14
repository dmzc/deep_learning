import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from commons.utils import smooth_curve
from commons.multi_layer_net import MultiLayerNet
from commons.weights_updaters import (
    SGDWeightUpdater,
    MomentumWeightUpdater,
    AdaGradWeightUpdater,
    AdamWeightUpdater,
    IWeightUpdater,
)

# 梯度优化器-神经网络

(x_train, t_train), (x_test, t_test) = load_mnist(flatten=True, one_hot_label=True)
train_size = x_train.shape[0]
batch_size = 100
max_iterations = 2000

weight_updaters: dict[str, IWeightUpdater] = {
    "SGD": SGDWeightUpdater(),
    "Momentum": MomentumWeightUpdater(),
    "AdaGrad": AdaGradWeightUpdater(),
    "Adam": AdamWeightUpdater(),
}

networks: dict[str, MultiLayerNet] = {}
train_losses: dict[str, list[float]] = {}
for key, weight_updater in weight_updaters.items():
    networks[key] = MultiLayerNet(
        input_nerous=784,
        hidden_nreous=[100, 100, 100],
        output_nerous=10,
        weight_decay_lambda=0.01,
        use_dropout=False,
        dropout_ratio=0.5,
        use_batchnorm=False,
    )
    train_losses[key] = []
for index in range(max_iterations):
    batch_mask = np.random.choice(train_size, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]
    for key, network in networks.items():
        loss = network.loss(x_batch, t_batch)
        grads = network.gradient(x_batch, t_batch)
        weight_updaters[key].update(network._weights, grads)
        train_losses[key].append(loss)
markers = {"SGD": "o", "Momentum": "x", "AdaGrad": "s", "Adam": "D"}
x = np.arange(max_iterations)
for key in weight_updaters.keys():
    plt.plot(
        x,
        smooth_curve(train_losses[key]),
        marker=markers[key],
        markevery=100,
        label=key,
    )
plt.xlabel("iterations")
plt.ylabel("loss")
# plt.ylim(0, 1)
plt.legend()
plt.show()
