# 初始化计数器
total_values = 0
missing_values = 0

# 读取文件并计算缺失率
with open('/home/duanlei/AccPriSTI/data/pm25/SampleData/pm25_missing.txt', 'r') as file:  # 请替换文件路径
    for line in file:
        # 去掉换行符并按逗号分割
        values = line.strip().split(',')
        
        # 计算当前行的总项数和缺失项数
        total_values += len(values) - 1  # 去掉日期时间列
        missing_values += values[1:].count('')  # 日期时间后从第二个项开始统计

# 计算缺失率
missing_rate = (missing_values / total_values) * 100
print(f"缺失率: {missing_rate:.2f}%")
