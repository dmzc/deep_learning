import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from commons.multi_layer_net import MultiLayerNet
from commons.weights_updaters import SGDWeightUpdater

# dropout防止过拟合

(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True)

# 为了再现过拟合，减少学习数据
x_train = x_train[:300]
t_train = t_train[:300]

network = MultiLayerNet(
    input_nerous=784,
    hidden_nreous=(100, 100, 100, 100, 100, 100),
    output_nerous=10,
    use_dropout=True,
    dropout_ratio=0.2,
)
optimizer = SGDWeightUpdater(lr=0.01)

train_size = x_train.shape[0]
batch_size = 100

train_loss_list = []
train_acc_list = []
test_acc_list = []

iter_per_epoch = max(train_size / batch_size, 1)
epoch_cnt = 0

max_iterations = 1000

for index in range(max_iterations):
    batch_mask = np.random.choice(train_size, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    grads = network.gradient(x_batch, t_batch)
    optimizer.update(network._weights, grads)

    if index % iter_per_epoch == 0:
        train_acc = network.accuracy(x_train, t_train)
        test_acc = network.accuracy(x_test, t_test)
        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)

        print(
            "epoch:"
            + str(epoch_cnt)
            + ", train acc:"
            + str(train_acc)
            + ", test acc:"
            + str(test_acc)
        )

        epoch_cnt += 1


# 3.绘制图形==========
markers = {"train": "o", "test": "s"}
x = np.arange(epoch_cnt)
plt.plot(x, train_acc_list, marker="o", label="train", markevery=10)
plt.plot(x, test_acc_list, marker="s", label="test", markevery=10)
plt.xlabel("epochs")
plt.ylabel("accuracy")
plt.ylim(0, 1.0)
plt.legend(loc="lower right")
plt.show()
