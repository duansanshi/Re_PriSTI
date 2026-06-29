import os
import re

def rename_from_temp(folder_path, start_idx):
    # 匹配文件名模式：rename_数字.pt
    pattern = re.compile(r'rename_(\d+)\.pt')
    
    # 获取所有目标文件并提取数字部分
    files = []
    for filename in os.listdir(folder_path):
        match = pattern.match(filename)
        if match:
            num = int(match.group(1))
            files.append((num, filename))
    
    # 按数字升序排序文件
    files.sort(key=lambda x: x[0], reverse=True)  # 逆序排列以便从后向前处理
    
    # 创建一个映射，记录每个旧文件的新文件名
    rename_map = {}
    new_num = start_idx
    for old_num, old_name in reversed(files):  # 反向遍历以确保从最大的编号开始
        new_name = f'sample_{new_num }.pt'
        rename_map[old_name] = new_name
        new_num += 1
    
    # 执行重命名操作，从后向前进行以避免覆盖
    for old_name, new_name in rename_map.items():
        old_path = os.path.join(folder_path, old_name)
        new_path = os.path.join(folder_path, new_name)
        
        # 如果目标路径已存在，则先重命名该冲突文件
        while os.path.exists(new_path):
            # 生成临时的新文件名，防止覆盖
            temp_new_name = f"{new_name[:-3]}_temp.pt"
            temp_new_path = os.path.join(folder_path, temp_new_name)
            os.rename(new_path, temp_new_path)
            print(f"临时重命名冲突文件: {new_name} -> {temp_new_name}")
            
            # 更新rename_map中的冲突文件名
            rename_map = {k: (v if v != new_name else temp_new_name) for k, v in rename_map.items()}
        
        os.rename(old_path, new_path)
        print(f"重命名: {old_name} -> {new_name}")

if __name__ == "__main__":
    folder_path = "/home/duanlei/AccPriSTI/sample_pems08_ddpm_pristi/5"
    start_idx = 780*2
    rename_from_temp(folder_path, start_idx)