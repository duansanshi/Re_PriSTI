import matplotlib.pyplot as plt
import numpy as np

# 数据集和方法名称
datasets = ["AQI-36", "METR-LA", "PeMS-04", "PeMS-08"]
methods = ["PriSTI", "ConsisDiffI", "FastSTI2A", "FastSTI2NA", "FastSTI4A", "FastSTI4NA"]

# 数据
values = [
    [171.6, 1.3, 22.7, 170.1, 36.8, 185.9],  # AQI-36
    [115.8, 1.2, 18.9, 116.4, 37.1, 135.5],  # METR-LA
    [172.9, 1.7, 26.1, 174.3, 54.2, 201.8],  # PeMS-04
    [79.3, 0.9, 13.5, 80.2, 25.8, 92.9],     # PeMS-08
]

# 配置图表
x = np.arange(len(methods))  # 方法对应的 x 坐标
colors = plt.cm.tab10.colors  # 使用颜色映射

# 创建2x2子图布局，并设置更高分辨率的 DPI
fig, axes = plt.subplots(2, 2, figsize=(14, 12), dpi=600)  # 设置更高的 dpi 和更大的图像尺寸
axes = axes.flatten()  # 将axes展平成一维数组，便于迭代

# 绘制每个数据集的柱状图
for i, (dataset, ax) in enumerate(zip(datasets, axes)):
    ax.bar(x, values[i], color=colors[:len(methods)], alpha=0.8, tick_label=None)
    ax.set_title(f"{dataset}", fontsize=16)
    #ax.set_xlabel('Methods', fontsize=14)
    ax.set_ylabel('Inference time', fontsize=14)
    ax.grid(True, axis='y', linestyle='--', alpha=0.7)
    ax.set_ylim(0, max(max(values[i]), 250))  # 设置y轴的范围，避免数据被压缩

# 调整布局，避免标签重叠
plt.tight_layout()

# 保存高分辨率图像
plt.savefig('high_res_bar_chart.png', dpi=600)


