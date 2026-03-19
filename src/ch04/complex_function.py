import numpy as np
import matplotlib.pyplot as plt

# 1. 生成数据 (模拟 x0, x1 的取值范围)
# linspace 生成从 -3 到 3 的 100 个点，密度足够平滑
x0 = np.linspace(-3, 3, 100)
x1 = np.linspace(-3, 3, 100)

# 2. 生成网格矩阵 (广播机制) x0 按行重复得到矩阵 X0，x1 按列重复得到矩阵 X1，然
# 后后续操作中X0 和 X1 会自动扩展为对应位置的元素，形成二元函数的输入网格，这个
# 网格是一个全平面网格，x0中每个数和x1中每个数都是全排列
X0, X1 = np.meshgrid(x0, x1)

# 3. 定义曲面函数
# 观察图形：这是一个标准的二元二次函数 z = x^2 + y^2 + 微小扰动
# 图片中间有轻微的突起，这里用 (X0**2 + X1**2) * 1.2 + 2 模拟高度
Z = (X0 ** 2 + X1 ** 2) * 1.2 + 2

# 4. 创建画布并绘制3D曲面
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

# 绘制曲面 (rstride/cstride 控制网格密度，cmap 选择灰度风格)
# 图片使用的是黑白网格线，故使用 gray 色图
surf = ax.plot_surface(X0, X1, Z, cmap='gray', linewidth=0.5, antialiased=True)

# 5. 设置坐标轴标签 (对应图片中的 x0, x1, (x))
ax.set_xlabel('$x_0$', fontsize=12)
ax.set_ylabel('$x_1$', fontsize=12)
ax.set_zlabel('$f(x_0,x_1)$', fontsize=12, rotation=0) # 调整Z轴标签旋转角度以匹配原图

# 6. 调整视角 (让正面看起来像原图)
ax.view_init(elev=25, azim=-55)

plt.show()