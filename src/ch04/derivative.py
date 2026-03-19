# coding: utf-8
# 数据差分求导数
import numpy as np
import matplotlib.pyplot as plt


def numerical_diff(f, x):
    """
    中值差分，通过泰勒定理可以知道中值差分的误差是O(h^2)，要由于前向差分、后向差
    分的
    """
    h = 1e-4  # 0.0001
    return (f(x + h) - f(x - h)) / (2 * h)


# 目标函数
def dest_function(x):
    return 0.01 * x**2 + 0.1 * x


# 目标函数的切线，返回某一个点的切线函数
def tangent_line(f, x):
    d = numerical_diff(f, x)
    print(d)
    y = f(x) - d * x
    return lambda t: d * t + y


if __name__ == "__main__":
    x = np.arange(0.0, 20.0, 0.1)
    y = dest_function(x)
    plt.xlabel("x")
    plt.ylabel("f(x)")

    tangent_function = tangent_line(dest_function, 5)
    y2 = tangent_function(x)

    # 目标函数
    plt.plot(x, y)
    # 目标函数在5这个值的切线
    plt.plot(x, y2)
    plt.show()
    pass
