import h5py
import numpy as np

# 指定文件路径
#h5_file_path = '/home/duanlei/AccPriSTI/data/pems_04/PEMS04/pems04.h5'
#h5_file_path = '/home/duanlei/AccPriSTI/data/metr_la/metr_la.h5'
h5_file_path = '/home/duanlei/AccPriSTI/data/PEMS08/pems08.h5'

# 读取 .h5 文件
with h5py.File(h5_file_path, 'r') as f:
    # 查看文件中的所有数据集名称
    print("Datasets in the file:", list(f.keys()))
    
    # 假设数据集名称为 'pems04_data'，可以这样读取
    data = f['df'][:]
    
    # 查看数据形状和部分内容
    print("Data shape:", data.shape)
    print("First few entries:\n", data[:5])

 # 检查数据中是否包含零
    contains_zero = np.any(data == 0)
    print("数据中是否包含零值:", contains_zero)
    
    # 如果包含零，可以查看零值的数量
    zero_count = np.sum(data == 0)
    print("零值的数量:", zero_count)
    #count = 16992*307
    count = 34522*207
    print(zero_count/count)