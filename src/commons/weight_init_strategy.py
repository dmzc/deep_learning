from enum import Enum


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
