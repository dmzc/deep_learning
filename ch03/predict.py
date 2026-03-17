import pickle
import numpy as np
import os, sys
from ch03.functions import sigmoid, softmax

sys.path.append(os.pardir)
from dataset.mnist import load_mnist


def init_network():
    network = {}
    # 拼接路径（自动适配 Windows/Linux/Mac） 
    # 
    # sample_weight.pkl为已经训练好的权重数据
    current_folder = os.path.dirname(__file__)
    weight_path = os.path.join(current_folder, "sample_weight.pkl")
    with open(weight_path, "rb") as f:
        network = pickle.load(f)
    return network


def predict(network, x, log=True):
    W1, W2, W3 = network["W1"], network["W2"], network["W3"]
    b1, b2, b3 = network["b1"], network["b2"], network["b3"]
    a1 = np.dot(x, W1) + b1
    z1 = sigmoid(a1)
    if log:
        print(x.shape, W1.shape, b1.shape, a1.shape, z1.shape)
    a2 = np.dot(z1, W2) + b2
    z2 = sigmoid(a2)
    if log:
        print(W2.shape, b2.shape, a2.shape, z2.shape)
    a3 = np.dot(z2, W3) + b3
    z3 = softmax(a3)
    if log:
        print(W3.shape, b3.shape, a3.shape, z3.shape)
    return z3


def get_data():
    (x_train, t_train), (x_test, t_test) = load_mnist(
        flatten=True, normalize=True, one_hot_label=False
    )
    return x_test, t_test


if __name__ == "__main__":
    network = init_network()
    x_test, t_test = get_data()
    accuracy_cnt = 0
    for i in range(len(x_test)):
        # 这里可以取一批数据进行批处理
        y = predict(network, x_test[i], log=i == 0)
        p = np.argmax(y)
        if p == t_test[i]:
            accuracy_cnt += 1
    print("Accuracy: " + str(float(accuracy_cnt) / len(x_test)))
    pass
