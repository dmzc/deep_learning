import numpy as np

from commons.activation_funtions import sigmoid, softmax

"""
输出层两个节点，隐藏层1有3个节点，隐藏层2有2个节点，输出层有2个节点

初始神经网络权重参数
"""
network = {
    # 第一层权重矩阵
    "W1": np.array([[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]]),
    # 第一层偏置向量
    "b1": np.array([0.1, 0.2, 0.3]),
    # 第二层权重矩阵
    "W2": np.array([[0.1, 0.4], [0.2, 0.5], [0.3, 0.6]]),
    # 第二层偏置向量
    "b2": np.array([0.1, 0.2]),
    # 第三层权重矩阵
    "W3": np.array([[0.1, 0.3], [0.2, 0.4]]),
    # 第三层偏置向量
    "b3": np.array([0.1, 0.2]),
}

"""
前向传播结果
"""
forward_result = {}


def forward(x: np.typing.NDArray[np.number]):
    """
    前向传播
    """
    W1, W2, W3 = network["W1"], network["W2"], network["W3"]
    b1, b2, b3 = network["b1"], network["b2"], network["b3"]
    # 第一层输入矩阵
    a1 = np.dot(x, W1) + b1
    z1 = sigmoid(a1)
    a2 = np.dot(z1, W2) + b2
    z2 = sigmoid(a2)
    a3 = np.dot(z2, W3) + b3
    z3 = sigmoid(a3)
    forward_result["a1"] = a1
    forward_result["z1"] = z1
    forward_result["a2"] = a2
    forward_result["z2"] = z2
    forward_result["a3"] = a3
    forward_result["z3"] = z3
    return z3


if __name__ == "__main__":
    result = forward(np.array([1.0, 0.5]))
    
    # 输出层激活函数是恒等函数，用于回归问题
    print(result)
    
    # 输出层的激活函数是softmax函数，用于分类问题
    print(softmax(result))
