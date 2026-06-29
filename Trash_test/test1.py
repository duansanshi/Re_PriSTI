import torch
import torch.nn as nn

# 定义转置卷积层
deconv = nn.ConvTranspose2d(in_channels=3, out_channels=1, kernel_size=4, stride=2, padding=1)

# 输入张量 (batch_size=1, in_channels=3, height=8, width=8)
input_tensor = torch.randn(1, 3, 8, 8)

# 前向传播
output_tensor = deconv(input_tensor)

print(f"输入形状: {input_tensor.shape}")
print(f"输出形状: {output_tensor.shape}")
