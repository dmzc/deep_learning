import numpy as np

# 示例：模拟MNIST数据结构变化
# 假设我们有3张2x2的灰度图像（简化版MNIST）

# 1. 原始数据：图像像素展开为一维数组
# 每张图像2x2=4个像素，3张图像总共有3x4=12个像素
flattened_data = np.array([
    [1, 2, 3, 4],      # 第1张图像的像素（展平为1行4列）
    [5, 6, 7, 8],      # 第2张图像的像素
    [9, 10, 11, 12]    # 第3张图像的像素
])

print("1. 展平数据 (flatten=True):")
print(f"形状: {flattened_data.shape}")
print(f"数据:\n{flattened_data}")
print()

# 2. 转换为适合卷积网络的格式：reshape(-1, 1, 2, 2)
# -1: 自动计算图像数量（这里是3）
# 1: 通道数（灰度图只有1个通道）
# 2: 图像高度
# 2: 图像宽度
reshaped_data = flattened_data.reshape(-1, 1, 2, 2)

print("2. 卷积网络格式 (flatten=False):")
print(f"形状: {reshaped_data.shape}")
print(f"数据:\n{reshaped_data}")
print()

# 3. 如何访问具体的像素
print("3. 访问数据示例:")
# 访问第1张图像的第1个通道的第2行第2列像素
pixel = reshaped_data[0, 0, 1, 1]
print(f"第1张图像(索引0)的第1个通道(索引0)的第2行(索引1)第2列(索引1)像素值: {pixel}")

# 4. 在实际MNIST中的应用
print("\n4. MNIST实际应用:")
print("- flatten=True: (60000, 784) → 适合全连接网络")
print("- flatten=False: (60000, 1, 28, 28) → 适合卷积网络")
