import numpy as np
import matplotlib.pyplot as plt

from commons.activation_funtions import step_function, sigmoid, relu, softmax


if __name__ == "__main__":

    # 阶跃函数图形
    x = np.arange(-5.0, 5.0, 0.1)
    y = step_function(x)
    plt.plot(x, y, linestyle="--", label="阶跃函数")

    # sigmoid函数图形
    x = np.arange(-5.0, 5.0, 0.1)
    y = sigmoid(x)
    plt.plot(x, y, label="sigmoid函数")

    # relu函数图形
    x = np.arange(-5.0, 5.0, 0.1)
    y = relu(x)
    plt.plot(x, y, linestyle=":", label="relu函数")

    # 将y轴范围限制在-0.1到1.1之间
    plt.ylim(-0.1, 1.1)
    # 显示图例
    plt.legend()
    plt.show()
