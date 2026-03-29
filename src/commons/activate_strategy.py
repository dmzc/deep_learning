from enum import Enum


class ActivationStrategy(Enum):
    """
    激活函数枚举类
    """

    # 阶跃函数
    STEP = "step"
    # sigmoid函数
    SIGMOID = "sigmoid"
    # relu函数
    RELU = "relu"


class WeightInitStrategy(Enum):
    """
    权重初始化策略枚举类
    """

    # 正态分布初始化
    NORMAL = "normal"
    # Xavier初始化，适用于sigmod函数
    XAVIER = "xavier"
    # He初始化，适用于relu函数
    HE = "he"
