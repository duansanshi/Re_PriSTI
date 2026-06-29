import os

def rename_to_temp(folder_path):
    # 获取所有目标文件
    files = [f for f in os.listdir(folder_path) if f.endswith('.pt')]
    
    # 按照原始文件名排序（可选）
    files.sort()
    
    # 生成新文件名并重命名
    new_num = 0
    for old_name in files:
        new_name = f'rename_{new_num}.pt'
        old_path = os.path.join(folder_path, old_name)
        new_path = os.path.join(folder_path, new_name)
        
        # 避免覆盖已存在的文件（理论上不会发生，因为我们是按顺序重命名）
        if os.path.exists(new_path):
            print(f"警告：{new_name} 已存在，跳过重命名 {old_name}")
            continue
        
        os.rename(old_path, new_path)
        print(f"重命名: {old_name} -> {new_name}")
        new_num += 1

if __name__ == "__main__":
    folder_path = "/home/duanlei/AccPriSTI/sample_pems08_ddpm_pristi/5"
    rename_to_temp(folder_path)