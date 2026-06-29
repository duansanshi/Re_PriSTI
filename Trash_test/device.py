import torch

# 检查是否支持 CUDA
if torch.cuda.is_available():
    device_index = 4  # 这里对应的是 'cuda:0'
    device_name = torch.cuda.get_device_name(device_index)
    device_properties = torch.cuda.get_device_properties(device_index)

    print(f"Device Index: cuda:{device_index}")
    print(f"Device Name: {device_name}")
    print(f"Total Memory (GB): {device_properties.total_memory / (1024 ** 3):.2f} GB")
    print(f"Multi-Processor Count: {device_properties.multi_processor_count}")
    print(f"CUDA Capability (Major.Minor): {device_properties.major}.{device_properties.minor}")
else:
    print("CUDA is not available on this system.")
