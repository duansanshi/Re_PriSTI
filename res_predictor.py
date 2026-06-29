import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import torch.nn.functional as F

def Conv1d_with_init(in_channels, out_channels, kernel_size):
    layer = nn.Conv1d(in_channels, out_channels, kernel_size)
    nn.init.kaiming_normal_(layer.weight)
    return layer

class PredictorModel(nn.Module):
    def __init__(self, d_model=64, nhead=8, num_layers=6):
        super(PredictorModel, self).__init__()
        self.channels = d_model
        self.input_projection = Conv1d_with_init(3, self.channels, 1)
        self.mid_projection = Conv1d_with_init(self.channels, self.channels, 1)
        self.output_projection = Conv1d_with_init(self.channels, 1, 1)
        
        # 使用Transformer Encoder
        encoder_layers = TransformerEncoderLayer(d_model, nhead, dropout=0.1, activation='relu')
        self.transformer_encoder = TransformerEncoder(encoder_layers, num_layers)
        
        # 添加ReLU激活层以增加非线性
        self.activation = nn.ReLU()

    def forward(self, x, cond_mask, sample):
        B, K, L = x.shape
        x = x * cond_mask
        x = x.unsqueeze(1)
        cond_mask = cond_mask.unsqueeze(1)
        sample = sample.unsqueeze(1)
        
        # 整合已知真实数据与条件掩码
        input_data = torch.cat([x, cond_mask, sample], dim=1).reshape(B, 3, K*L)  # 形状变为 [B, 3, K, L]

        feature = self.input_projection(input_data)  # [B, channels, K*L]
        feature = self.activation(feature)  # 激活层
        feature = feature.reshape(B, self.channels, K, L)
        feature = feature.permute(0, 2, 3, 1).reshape(B*K, L, self.channels)  # (B*K, L, channels)

        feature = self.transformer_encoder(feature)  # (B*K, L, channels)
        feature = feature.reshape(B, K, L, self.channels).permute(0, 3, 1, 2).reshape(B, self.channels, K*L)  # [B, channels, K*L]

        feature = self.activation(feature)  # 另一个激活层增加非线性
        mid = self.mid_projection(feature) # [B, channels, K*L]
        out = self.output_projection(feature)  # [B, 1, K*L]
        res = out.reshape(B, 1, K, L).squeeze(1)  # [B, K, L]

        return res



if __name__=='__main__':
    # 创建模型实例
    model = PredictorModel()

    # 假设数据
    B, K, L = 4, 36, 36
    X = torch.randn(B, K, L)
    cond_mask = torch.randint(0, 2, (B, K, L)).float()
    init_noise_tensor = torch.randn(B, K, L) 

    # 计算权重
    probs = model(X, cond_mask, init_noise_tensor)
    print(probs)
    _, max_indices = torch.max(probs, dim=1)

    one_hot_weights = F.one_hot(max_indices,num_classes=10).float()
    one_hot_weights = one_hot_weights.view(B,10,K,L)