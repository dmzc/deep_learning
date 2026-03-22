import numpy as np
import time as time
import matplotlib
# matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset.mnist import load_mnist

from ch04.two_layers_net import TwoLayersNet


if __name__ == "__main__":
    (x_train, t_train), (x_test, t_test) = load_mnist(
        flatten=True, normalize=True, one_hot_label=True
    )
    train_loss_list = []
    train_acc_list = []
    test_acc_list = []

    # 超参数

    # 训练次数
    train_size = 100000 
    # 每次抽取的样本数
    batch_size = 1000
    # 总样本数
    sample_size = x_train.shape[0]
    # 遍历多少遍算一轮（一轮意思为所有样本数都计算了一遍）
    epoch = max(train_size / batch_size, 1)
    # 学习率
    lr = 0.1

    net = TwoLayersNet(784, 50, 10)
    total_start_time = time.time()
    for i in range(train_size):
        batch_mask = np.random.choice(sample_size, batch_size)
        x_batch = x_train[batch_mask]
        t_batch = t_train[batch_mask]
        start_time = time.time()
        # 数值微分法计算梯度，很慢grad = net.gradient(x_batch, t_batch)
        grad = net.gradient1(x_batch, t_batch)
        # print(f"计算一次梯度耗时: {time.time() - start_time:.6f}秒")
        for key in ("W1", "b1", "W2", "b2"):
            net.params[key] -= lr * grad[key]
        start_time = time.time()
        loss = net.loss(x_batch, t_batch)
        # print(f"计算一次损失耗时: {time.time() - start_time:.6f}秒")
        train_loss_list.append(loss)
        # if i % epoch == 0:
        #     train_acc_list.append(net.accuracy(x_train, t_train))
        #     test_acc_list.append(net.accuracy(x_test, t_test))
    print(f"训练总耗时: {time.time() - total_start_time:.6f}秒")
    # print(train_loss_list)

    # 绘制损失随迭代次数的变化图形
    plt.figure()
    plt.plot(np.arange(len(train_loss_list)), train_loss_list, "b-")
    plt.xlabel("迭代次数")
    plt.ylabel("损失值")
    plt.title("训练损失随迭代次数变化")
    plt.grid(True)
    plt.show()

    # plt.figure()
    # plt.plot(np.arange(len(train_acc_list)), train_acc_list, "b-", label="train acc")
    # plt.plot(np.arange(len(test_acc_list)), test_acc_list, "r-", label="test acc")
    # plt.xlabel("epochs")
    # plt.ylabel("accuracy")
    # plt.title("训练准确率随迭代次数变化")
    # plt.grid(True)
    # plt.legend()
    # plt.show()
