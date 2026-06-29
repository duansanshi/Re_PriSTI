import torch
import torch.nn.functional as F
a = torch.randn(4,36,36)
b = torch.randn(4,36,36)
mse = F.mse_loss(a,b)
print(mse)