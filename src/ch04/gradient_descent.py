# 梯度下降法 + 数值微分方法求梯度，实际中并不用，因为当网络结构比较复杂时，前向
# 传播太耗费性能，只用作验证
import numpy as np
import matplotlib.pyplot as plt

from ch04.partial_derivative import numerical_gradient


def dest_function(x):
    # x0**2+x1**2
    return np.sum(x**2)


def gradient_descent(f, init_x, lr=0.01, epoch=100):
    """
    数值微分法求梯度
    f -- 函数
    init_x -- 自变量初始值
    lr -- 学习率
    epoch -- 迭代轮数
    return -- 最优自变量值，迭代历史自变量值
    """
    x: np.ndarray = init_x
    x_history = []
    x_grad = []
    for i in range(epoch):
        x_history.append(x.copy())
        grad = numerical_gradient(f, x)
        x_grad.append(grad.copy())
        x -= lr * grad
    x_history.append(x.copy())
    x_grad.append(numerical_gradient(f, x))
    return x, np.array(x_history), np.array(x_grad)


if __name__ == "__main__":
    lr = 0.1
    epoch = 100
    init_x = np.array([-3.0, 1.0])
    x, x_history, x_grad = gradient_descent(
        dest_function,
        init_x,
        lr,
        epoch,
    )
    # print("最优解：",x, "\n\n")
    # print("梯度：",x_grad,"\n\n")
    # print("迭代历史：",x_history)
    
    # 通过(-5, 0)，(5, 0)两个点画一条线
    plt.plot([-5, 5], [0, 0], "--b")
    plt.plot([0, 0], [-5, 5], "--b")
    plt.plot(x_history[:, 0], x_history[:, 1], "o")

    plt.xlim(-5, 5)
    plt.ylim(-5, 5)
    plt.xlabel("X0")
    plt.ylabel("X1")
    plt.show()
