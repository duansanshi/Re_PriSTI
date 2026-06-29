import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl
from matplotlib.gridspec import GridSpec

# 设置全局字体大小
mpl.rcParams.update({'font.size': 20})

# 颜色
colors = ['#1f77b4', '#ff7f0e', '#9cc9e8', '#d4e7f7', '#ff9f40']
uniform_color = '#9cc9e8'

# 数据
sampling_path_length = [1, 4, 7, 10, 15, 20]
mae_values_path = [20.61, 9.26, 8.84, 8.94, 9.06, 9.18]
flops_values_path = [t * 10 * 0.28 for t in sampling_path_length]

sampling_numbers = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
mae_values_cms = [9.28, 8.84, 8.85, 8.87, 8.85, 8.87, 8.87, 8.87, 8.88, 8.88, 8.88]
mae_values_new = [11.5, 9.29, 9.09, 8.99, 8.96, 8.95, 8.91, 8.91, 8.9, 8.89, 8.9]
flops_values = [n * 7 * 0.28 for n in sampling_numbers]

labels_ratio = ['100', '70', '50', '30', '0']
mae_values_ratio = [9.05, 9.02, 9.09, 9.1, 9.25]

# 创建图形和GridSpec
fig = plt.figure(figsize=(22, 3))
gs = GridSpec(1, 3, width_ratios=[1, 1, 1], wspace=1.0)

# 左图
ax0 = fig.add_subplot(gs[0])
y_min_path = min(mae_values_path) - 0.5
y_max_path = max(mae_values_path) + 0.15
ax0.plot(sampling_path_length, mae_values_path, marker='o', color=colors[0], linewidth=2, markersize=6, label='CM')
ax0.set_ylabel('MAE', fontsize=20)
ax0.set_xlabel(r"(a) Sampling path length $\mathtt{T}$'", fontsize=20)
ax0.set_xticks(sampling_path_length)
ax0.set_ylim([y_min_path, y_max_path])
ax0_flops = ax0.twinx()
bar_width = 1.5
bars0 = ax0_flops.bar(sampling_path_length, flops_values_path, width=bar_width, color=colors[2], alpha=0.5, label='FLOPs')
ax0_flops.set_ylabel('FLOPs (G)', fontsize=20)
ax0_flops.set_ylim([0, max(flops_values_path) * 1.2])
ax0.legend(handles=[ax0.lines[0], bars0], labels=['CM', 'FLOPs'], loc='center', bbox_to_anchor=(0.5, 0.9), fontsize=11, ncol=2)

# 中图
ax1 = fig.add_subplot(gs[1])
y_min_cms = min(min(mae_values_cms), min(mae_values_new)) - 0.5
y_max_cms = max(max(mae_values_cms), max(mae_values_new)) + 0.15
ax1.plot(sampling_numbers, mae_values_cms, marker='o', color=colors[0], linewidth=2, markersize=6, label='CM')
ax1.plot(sampling_numbers, mae_values_new, marker='s', color=colors[1], linewidth=2, markersize=6, label='DDPM')
ax1.set_ylabel('MAE', fontsize=20)
ax1.set_xlabel("(b) Sampling number n'", fontsize=20)
ax1.set_ylim([y_min_cms, y_max_cms])
ax1_flops = ax1.twinx()
bar_width = 4
bars1 = ax1_flops.bar(sampling_numbers, flops_values, width=bar_width, color=colors[2], alpha=0.5, label='FLOPs')
ax1_flops.set_ylabel('FLOPs (G)', fontsize=20)
ax1_flops.set_ylim([0, max(flops_values) * 1.2])
ax1.legend(handles=[ax1.lines[0], ax1.lines[1], bars1], labels=['CM', 'DDPM', 'FLOPs'], loc='center', bbox_to_anchor=(0.5, 0.9), fontsize=11, ncol=3)

# 右图，稍微左移
ax2 = fig.add_subplot(gs[2])
# 调整右图位置：通过修改gs[2]的宽度或位置
gs.update(wspace=0.4)  # 减小wspace以拉近右图
y_min_ratio = min(mae_values_ratio) - 0.5
y_max_ratio = max(mae_values_ratio) + 0.15
ax2.bar(labels_ratio, mae_values_ratio, color=uniform_color, edgecolor='black', width=0.6)
ax2.set_xlabel(r'(c) Mix-up rate $\eta$', fontsize=20)
ax2.yaxis.set_label_position("left")
ax2.yaxis.tick_left()
ax2.set_ylabel('MAE', fontsize=20)
ax2.set_ylim([y_min_ratio, y_max_ratio])

# 保存图形
plt.savefig("combined_mae_flops_analysis.pdf", format='pdf', bbox_inches='tight', dpi=300)
plt.close(fig)