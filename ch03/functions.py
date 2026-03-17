import numpy as np
import matplotlib.pyplot as plt


# def step_function(x: np.typing.NDArray[np.number]):
#     """
#     阶跃函数
#     """
#     y: np.typing.NDArray[np.bool_] = x > 0
#     return y.astype(np.int32)


def step_function(x: np.typing.NDArray[np.number]):
    """
    阶跃函数
    """
    return np.array(x > 0, dtype=np.int32)


def sigmoid(x: np.typing.NDArray[np.number]):
    """
    sigmoid函数
    """
    return 1 / (1 + np.exp(-x))


def relu(x: np.typing.NDArray[np.number]):
    """
    relu函数
    """
    return np.maximum(0, x)


def softmax(x: np.typing.NDArray[np.number]):
    """
    softmax函数输出层如果是回归问题，一般是激活函数就是恒等函数；如果是分类问
    题，可以加一个softmax函数，将输出转换为概率，概率最大的哪个就是分类结果。

    注意，这里有一个技巧，如果x比较大，比如1000，那么exp(1000)就会非常大，会导致
    计算结果不稳定，所以一般会减去一个常数c，比如max(x)，这样exp(x-c)就不会那么
    大了。（从数学形式可以证明减去常数也不会太大影响）
    """
    c = np.max(x)
    exp_x = np.exp(x - c)
    sum_exp_x = np.sum(exp_x)
    return exp_x / sum_exp_x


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
