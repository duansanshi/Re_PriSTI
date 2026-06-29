import matplotlib.pyplot as plt
import numpy as np
plt.rcParams['font.family'] = 'Microsoft YaHei'
plt.rcParams['axes.unicode_minus'] = False


# 1. 准备数据
datasets = ['AQI36', 'PeMS08', 'PeMS04']
base_models = ['CSDI', 'PriSTI', 'Score-CDM']
methods = ['DDPM', 'TurboDTI-S1', 'TurboDTI-S2']

# 提取的具体数值
data_aqi36 = [
    [9.56, 9.62, 9.45],    # CSDI (DDPM, TurboDTI-S1, TurboDTI-S2)
    [8.90, 8.92, 9.01],    # PriSTI
    [11.23, 11.35, 11.37]  # Score-CDM
]

data_pems08 = [
    [10.44, 10.45, 10.53], # CSDI
    [9.91, 9.99, 10.10],   # PriSTI
    [11.13, 10.91, 11.26]  # Score-CDM
]

data_pems04 = [
    [15.44, 15.45, 15.51], # CSDI
    [14.60, 14.58, 14.64], # PriSTI
    [15.84, 15.49, 15.59]  # Score-CDM
]

all_data = [data_aqi36, data_pems08, data_pems04]
y_limits = [(8.5, 11.6), (9.5, 11.5), (14.0, 16.5)]

# 2. 图表设置
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
colors = ['#8ECFC9', '#FFBE7A', '#FA7F6F']  # 可以根据您的喜好更改颜色配色
bar_width = 0.25
x = np.arange(len(base_models))

# 3. 绘制每个子图
for i, ax in enumerate(axes):
    data = np.array(all_data[i])
    
    # 画每种方法的柱子
    for j in range(len(methods)):
        # x 坐标需要偏移以使得柱子并排显示
        bars = ax.bar(x + j * bar_width - bar_width, data[:, j], bar_width, label=methods[j], color=colors[j], edgecolor='black', linewidth=0.5)
        
        # 在柱子上添加数值标签
        for bar in bars:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, yval, f'{yval:.2f}', va='bottom', ha='center', fontsize=8)
            
    # 设置子图的标题、坐标轴标签等
    ax.set_title(datasets[i], fontsize=12)
    ax.set_ylabel('MAE', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(base_models, fontsize=12)
    ax.set_ylim(y_limits[i])
    
    # 隐藏上方和右方的边框使图表看起来更干净
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # 添加网格线
    ax.grid(axis='y', linestyle='--', alpha=0.7)

# 4. 添加统一的图例
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=3, frameon=False, fontsize=12)

# 5. 调整布局并展示/保存
plt.tight_layout()
plt.show()

# 如果要保存为pdf，可以取消下方注释
plt.savefig("mae_acceleration_comparison_recreated.pdf", bbox_inches='tight')