import numpy as np


def mean_squared(y, t):
    """
    均方误差损失函数
    """
    return 0.5 * np.sum((y - t) ** 2)


def cross_entropy(y, t: np.ndarray):
    """
    交叉熵损失函数
    """
    if y.ndim == 1:
        # 将单样本统一为多样本形式
        t = t.reshape(1, t.size)
        y = y.reshape(1, y.size)

    # 监督数据是one-hot-vector的情况下，转换为正确解标签的索引
    
    # axis为1时按行比较，为0时按列比较
    
    # t = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]  => [1, 2, 3]
    if t.size == y.size:
        t = t.argmax(axis=1)

    batch_size = y.shape[0] #样本数
    
    # np.arange(batch_size)生成一个样本数相同的数组，代表取第几个样本的值，t为多个样本最大值数组索引。
    
    # 二维数组的索引取数组，代表要批量操作
    return -np.sum(np.log(y[np.arange(batch_size), t] + 1e-7)) / batch_size
