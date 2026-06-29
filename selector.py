import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import torch.nn.functional as F

class WeightModel(nn.Module):
    def __init__(self, seq_len=36,d_model=32, nhead=8, num_layers=6):
        super(WeightModel, self).__init__()
        
        # 使用Transformer Encoder
        encoder_layers = TransformerEncoderLayer(d_model, nhead)
        self.transformer_encoder = TransformerEncoder(encoder_layers, num_layers)
        self.fc = nn.Linear(3*seq_len,d_model)

        # 输出层用于预测每个噪声级别的权重
        self.out = nn.Linear(d_model, 36)  # 10个噪声级别

    def forward(self, x, cond_mask, init_noise):
        B, K, L = x.shape
        x = x*cond_mask
        # 整合真实数据与条件掩码
        input_data = torch.cat([x, cond_mask], dim=-1)  # 形状变为 [B, K, 2*L]
        
        # 重复输入数据以匹配噪声的数量
        input_data_repeated = input_data.unsqueeze(1).repeat(1, 10, 1, 1)  # 形状变为 [B, 10, K, 2*L]
        input_data_flattened = input_data_repeated.view(B * 10, K, -1)
        
        # 连接噪声数据
        init_noise_flattened = init_noise.view(B * 10, K, L)
        combined_input = torch.cat([input_data_flattened, init_noise_flattened], dim=-1) #[B*10,K,3*L]

        emb = self.fc(combined_input)
        
        
        # 通过Transformer Encoder
        output = self.transformer_encoder(emb)
        
        # 预测每个噪声级别的权重
        weights = self.out(output)
        
        weights = weights.view(B, 10, K, L)
        #print(weights.shape)
        probs = F.softmax(weights,dim=1)
        # 取最大值索引
        
       

        return probs


if __name__=='__main__':
    # 创建模型实例
    model = WeightModel(seq_len=36)

    # 假设数据
    B, K, L = 32, 100, 36
    X = torch.randn(B, K, L)
    cond_mask = torch.randint(0, 2, (B, K, L)).float()
    init_noise = [torch.randn(B, K, L) for _ in range(10)]
    init_noise_tensor = torch.stack(init_noise, dim=1)

    # 计算权重
    probs = model(X, cond_mask, init_noise_tensor)
    print(probs)
    _, max_indices = torch.max(probs, dim=1)

    one_hot_weights = F.one_hot(max_indices,num_classes=10).float()
    one_hot_weights = one_hot_weights.view(B,10,K,L)