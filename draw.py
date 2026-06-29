import matplotlib.pyplot as plt
import numpy as np

# 1. 准备数据
datasets = ['AQI36', 'PeMS08', 'PeMS04']
base_models = ['CSDI', 'PriSTI', 'Score-CDM']
methods = ['DDPM', 'TurboDTI-S1', 'TurboDTI-S2']

# 提取的具体数值
data_aqi36 = [
    [9.56, 9.62, 9.45],
    [8.90, 8.92, 9.01],
    [11.23, 11.35, 11.37]
]

data_pems08 = [
    [10.44, 10.45, 10.53],
    [9.91, 9.99, 10.10],
    [11.13, 10.91, 11.26]
]

data_pems04 = [
    [15.44, 15.45, 15.51],
    [14.60, 14.58, 14.64],
    [15.84, 15.49, 15.59]
]

all_data = [data_aqi36, data_pems08, data_pems04]
y_limits = [(8.5, 11.6), (9.5, 11.5), (14.0, 16.5)]

# 2. 图表设置：全部字体大小设为 20
plt.rcParams.update({
    'font.size': 20,
    'axes.titlesize': 20,
    'axes.labelsize': 20,
    'xtick.labelsize': 20,
    'ytick.labelsize': 20,
    'legend.fontsize': 20
})

fig, axes = plt.subplots(1, 3, figsize=(20, 6))

colors = ['#8ECFC9', '#FFBE7A', '#FA7F6F']
bar_width = 0.25
x = np.arange(len(base_models))

# 3. 绘制每个子图
for i, ax in enumerate(axes):
    data = np.array(all_data[i])

    for j in range(len(methods)):
        bars = ax.bar(
            x + j * bar_width - bar_width,
            data[:, j],
            bar_width,
            label=methods[j],
            color=colors[j],
            edgecolor='black',
            linewidth=0.5
        )

        # 在柱子上添加数值标签
        for bar in bars:
            yval = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                yval,
                f'{yval:.2f}',
                va='bottom',
                ha='center',
                fontsize=20
            )

    ax.set_title(datasets[i], fontsize=20)
    ax.set_ylabel('MAE', fontsize=20)
    ax.set_xticks(x)
    ax.set_xticklabels(base_models, fontsize=20)
    ax.tick_params(axis='both', labelsize=20)
    ax.set_ylim(y_limits[i])

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.grid(axis='y', linestyle='--', alpha=0.7)

# 4. 添加统一的图例
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc='upper center',
    bbox_to_anchor=(0.5, 1.08),
    ncol=3,
    frameon=False,
    fontsize=20
)

# 5. 调整布局并保存
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("mae_acceleration_comparison_recreated.pdf", bbox_inches='tight')
plt.show()