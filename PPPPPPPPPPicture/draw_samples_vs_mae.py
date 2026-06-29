import matplotlib.pyplot as plt

# Data with reversed x-axis order
sample_counts = [100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 5, 1]
mae_values = [8.93, 8.95, 8.95, 8.99, 8.99, 8.98, 8.98, 9.11, 9.15, 9.39, 9.81, 11.16]

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(sample_counts, mae_values, marker='o', linestyle='-', color='#84a9ac', linewidth=2, markersize=6)

# Titles and labels
#plt.title("MAE vs. Sample Counts", fontsize=16)
plt.xlabel("样本数量", fontsize=14)
plt.ylabel("平均绝对误差 (MAE)", fontsize=14)

# Aesthetics with reversed x-axis
plt.grid(True, linestyle='--', alpha=0.5)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlim(100, 0)  # Reversed x-axis from 100 to 1
plt.ylim(8.5, 12)

# Show plot
plt.show()
plt.savefig("PPPPPPPPPPicture/draw_samples_vs_mae.png")
