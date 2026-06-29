import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import torch.nn.functional as F


class PredictorModel_Median(nn.Module):
    def __init__(self, seq_length):
        super(PredictorModel_Median, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.fc = nn.Linear((seq_length+1) * 64, 1)

    def forward(self, x , cond_mask , samples ,samples_median):
        B, n , K, L = samples.shape
        x = x*cond_mask
        samples = samples * (1 - cond_mask.unsqueeze(1)) + x.unsqueeze(1) * cond_mask.unsqueeze(1) #[B,n,K,L]
        samples = torch.cat([samples,samples_median.unsqueeze(1)],dim=1) 
        # 将输入张量调整为 [B*K*L, 1, n]
        samples = samples.permute(0,2,3,1).reshape(B*K*L,n+1)
        samples = samples.unsqueeze(1) #[B*K*L,1,n]
        print(samples.shape)  
        
        # 通过卷积层
        samples = F.relu(self.conv1(samples))
        samples = F.relu(self.conv2(samples))
        
        # 将卷积后的张量展平
        samples = samples.view(samples.size(0), -1)
        
        # 通过全连接层
        result = self.fc(samples).squeeze(1)
        result = result.reshape(B,K,L)
        print(result.shape)  # 应输出 (batch_size,)
        return result

        

      

    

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