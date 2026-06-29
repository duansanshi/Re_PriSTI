import numpy as np
from sklearn.feature_selection import mutual_info_regression

# 创建两个随机变量的示例数据
X = np.random.normal(0, 10, size=100000)
noise = np.random.normal(0, 10, size=100000)
Y = X + noise

# 将X转换为正确的形状以符合sklearn的输入要求
X = X.reshape(-1, 1)

# 计算互信息
mi = mutual_info_regression(X, Y)

# mutual_info_regression返回一个数组，每个特征一个值，这里只有一个特征
print(f"Mutual Information: {mi[0]}")
