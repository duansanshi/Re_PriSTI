import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl

# 设置全局字体大小和LaTeX渲染
mpl.rcParams.update({'font.size': 20, 'font.weight': 'bold'})
plt.rcParams['text.usetex'] = True  # 启用LaTeX渲染以确保字体一致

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

labels_ratio = ['\\textbf{100\\%}', '\\textbf{70\\%}', '\\textbf{50\\%}', '\\textbf{30\\%}', '\\textbf{0\\%}']
mae_values_ratio = [9.05, 9.02, 9.09, 9.1, 9.25]

# 左图：单独保存
fig0 = plt.figure(figsize=(6.5, 3))  # 保持单个子图大小
ax0 = fig0.add_subplot(111)
y_min_path = min(mae_values_path) - 0.5
y_max_path = max(mae_values_path) + 0.15
ax0.plot(sampling_path_length, mae_values_path, marker='o', color=colors[0], linewidth=2, markersize=6, label='CM')
ax0.set_ylabel(r'\textbf{MAE}', fontsize=20)
ax0.set_xlabel(r'(\textbf{a}) Sampling path length $\mathtt{T}^\prime$', fontsize=22)
ax0.set_xticks(sampling_path_length)
ax0.set_xticklabels([f'\\textbf{{{x}}}' for x in sampling_path_length])  # Bold x-axis ticks
ax0.set_yticklabels([f'\\textbf{{{y:.2f}}}' if y % 1 else f'\\textbf{{{y:.0f}}}' for y in ax0.get_yticks()])  # Bold y-axis ticks
ax0.set_ylim([y_min_path, y_max_path])
ax0_flops = ax0.twinx()
bar_width = 1.5
bars0 = ax0_flops.bar(sampling_path_length, flops_values_path, width=bar_width, color=colors[2], alpha=0.5, label='FLOPs')
ax0_flops.set_ylabel(r'\textbf{FLOPs (G)}', fontsize=20)
ax0_flops.set_yticklabels([f'\\textbf{{{y:.1f}}}' if y % 1 else f'\\textbf{{{y:.0f}}}' for y in ax0_flops.get_yticks()])  # Bold y-axis ticks
ax0_flops.set_ylim([0, max(flops_values_path) * 1.2])
ax0.legend(handles=[ax0.lines[0], bars0], labels=[r'CM', r'\textbf{FLOPs of CM}'], loc='center', bbox_to_anchor=(0.5, 0.9), fontsize=11, ncol=2)
plt.tight_layout()
plt.savefig("subplot_left.svg", format='svg', bbox_inches='tight')
plt.close(fig0)

# 中图：单独保存
fig1 = plt.figure(figsize=(6.5, 3))  # 保持单个子图大小
ax1 = fig1.add_subplot(111)
y_min_cms = min(min(mae_values_cms), min(mae_values_new)) - 0.5
y_max_cms = max(max(mae_values_cms), max(mae_values_new)) + 0.15
ax1.plot(sampling_numbers, mae_values_cms, marker='o', color=colors[0], linewidth=2, markersize=6, label='CM')
ax1.plot(sampling_numbers, mae_values_new, marker='s', color=colors[1], linewidth=2, markersize=6, label='DDPM')
ax1.set_ylabel(r'\textbf{MAE}', fontsize=20)
ax1.set_xlabel(r'(\textbf{b}) Sampling number $n^\prime$', fontsize=22)
ax1.set_xticks(sampling_numbers)
ax1.set_xticklabels([f'\\textbf{{{x}}}' for x in sampling_numbers])  # Bold x-axis ticks
ax1.set_yticklabels([f'\\textbf{{{y:.2f}}}' if y % 1 else f'\\textbf{{{y:.0f}}}' for y in ax1.get_yticks()])  # Bold y-axis ticks
ax1.set_ylim([y_min_cms, y_max_cms])
ax1_flops = ax1.twinx()
bar_width = 4
bars1 = ax1_flops.bar(sampling_numbers, flops_values, width=bar_width, color=colors[2], alpha=0.5, label='FLOPs')
ax1_flops.set_ylabel(r'\textbf{FLOPs (G)}', fontsize=20)
ax1_flops.set_yticklabels([f'\\textbf{{{y:.1f}}}' if y % 1 else f'\\textbf{{{y:.0f}}}' for y in ax1_flops.get_yticks()])  # Bold y-axis ticks
ax1_flops.set_ylim([0, max(flops_values) * 1.2])
ax1.legend(handles=[ax1.lines[0], ax1.lines[1], bars1], labels=[r'CM', r'DDPM', r'\textbf{FLOPs of CM}'], loc='center', bbox_to_anchor=(0.5, 0.9), fontsize=11, ncol=3)
plt.tight_layout()
plt.savefig("subplot_middle.svg", format='svg', bbox_inches='tight')
plt.close(fig1)

# 右图：单独保存
fig2 = plt.figure(figsize=(6.5, 3))  # 保持单个子图大小
ax2 = fig2.add_subplot(111)
y_min_ratio = min(mae_values_ratio) - 0.5
y_max_ratio = max(mae_values_ratio) + 0.15
ax2.bar(labels_ratio, mae_values_ratio, color=uniform_color, edgecolor='black', width=0.6)
ax2.set_xlabel(r'(\textbf{c}) Mix-up rate $\eta$\%', fontsize=22)
ax2.yaxis.set_label_position("left")
ax2.yaxis.tick_left()
ax2.set_ylabel(r'\textbf{MAE}', fontsize=20)
ax2.set_ylim([y_min_ratio, y_max_ratio])
ax2.set_xticks(labels_ratio)
ax2.set_xticklabels(labels_ratio)  # Already bolded in labels_ratio
ax2.set_yticklabels([f'\\textbf{{{y:.2f}}}' if y % 1 else f'\\textbf{{{y:.0f}}}' for y in ax2.get_yticks()])  # Bold y-axis ticks
plt.tight_layout()
plt.savefig("subplot_right.svg", format='svg', bbox_inches='tight')
plt.close(fig2)