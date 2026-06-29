import torch

def welsch_biweight(samples, dim, c=2.9846):
                # 1. 计算中心值，通常是中位数
                center = torch.median(samples, dim=dim, keepdim=True).values
                
                # 2. 计算尺度值，通常是 MAD（中位数绝对偏差）
                mad = torch.median(torch.abs(samples - center), dim=dim, keepdim=True).values

                # 3. 计算标准化偏差
                u = (samples - center) / (mad * c)

                # 4. 计算 Welsch 损失的权重
                weights = torch.exp(-u ** 2)

                # 5. 计算加权均值
                weighted_sum = torch.sum(weights * samples, dim=dim)
                weight_sum = torch.sum(weights, dim=dim)
                welsch_mean = weighted_sum / weight_sum
                return welsch_mean

def fair_biweight(samples, dim, c=1.3998):
                # 1. 计算中心值，通常是中位数
                center = torch.median(samples, dim=dim, keepdim=True).values
                
                # 2. 计算尺度值，通常是 MAD（中位数绝对偏差）
                mad = torch.median(torch.abs(samples - center), dim=dim, keepdim=True).values

                # 3. 计算标准化偏差
                u = (samples - center) / (mad * c)

                # 4. 计算 Fair 损失的权重
                weights = 1 / (1 + torch.abs(u))

                # 5. 计算加权均值
                weighted_sum = torch.sum(weights * samples, dim=dim)
                weight_sum = torch.sum(weights, dim=dim)
                fair_mean = weighted_sum / weight_sum
                return fair_mean

def cauchy_biweight(samples, dim, c=4.685):
                # 1. 计算中心值，通常是中位数
                center = torch.median(samples, dim=dim, keepdim=True).values
                
                # 2. 计算尺度值，通常是 MAD（中位数绝对偏差）
                mad = torch.median(torch.abs(samples - center), dim=dim, keepdim=True).values

                # 3. 计算标准化偏差
                u = (samples - center) / (mad * c)

                # 4. 计算 Cauchy 损失的权重
                weights = 1 / (1 + u ** 2)

                # 5. 计算加权均值
                weighted_sum = torch.sum(weights * samples, dim=dim)
                weight_sum = torch.sum(weights, dim=dim)
                cauchy_mean = weighted_sum / weight_sum
                return cauchy_mean

def tukey_biweight(samples, dim, c=4.685,observed_data=None):
                # 1. 计算中心值，通常是中位数
                center = torch.median(samples, dim=dim, keepdim=True).values
                #center = torch.mean(samples, dim=dim, keepdim=True)
                #center = coeffs.unsqueeze(1)


                # 2. 计算尺度值，通常是 MAD（中位数绝对偏差）
                mad = torch.median(torch.abs(samples - center), dim=dim, keepdim=True).values

                # 3. 计算标准化偏差
                u = (samples - center) / (mad * c)

                # 4. 计算权重（对于偏差小于1的，计算权重；大于1的权重设为0）
                weights = (1 - u ** 2) ** 2
                weights = torch.where(torch.abs(u) <= 1, weights, torch.zeros_like(weights))

                # 5. 计算加权均值
                weighted_sum = torch.sum(weights * samples, dim=dim)
                weight_sum = torch.sum(weights, dim=dim)

                # 6. 返回加权均值
                biweight_mean = weighted_sum / weight_sum
                return biweight_mean

def cauchy_biweight_iterative(samples, dim, c=4.685, max_iter=10, tol=1e-4):
    # 初始化中心值为样本的中位数
    center = torch.median(samples, dim=dim, keepdim=True).values
    
    # 迭代计算
    for i in range(max_iter):
        # 计算尺度值（MAD）
        mad = torch.median(torch.abs(samples - center), dim=dim, keepdim=True).values
        mad = torch.where(mad == 0, torch.tensor(1e-6), mad)  # 避免 MAD 为零的情况

        # 计算标准化偏差
        u = (samples - center) / (mad * c)

        # 计算 Cauchy 双权损失的权重
        weights = 1 / (1 + u ** 2)

        # 计算新的加权均值
        weighted_sum = torch.sum(weights * samples, dim=dim)
        weight_sum = torch.sum(weights, dim=dim)
        new_center = weighted_sum / weight_sum

        # 检查收敛性
        if torch.max(torch.abs(new_center - center)) < tol:
            break
        
        # 更新中心值
        center = new_center.unsqueeze(dim)

    return new_center

def huber_estimator(samples, dim, c=1.345):
    # 1. 计算中心值，通常是中位数
    center = torch.median(samples, dim=dim, keepdim=True).values
    
    # 2. 计算尺度值，通常是 MAD（中位数绝对偏差）
    mad = torch.median(torch.abs(samples - center), dim=dim, keepdim=True).values
    mad = torch.where(mad == 0, torch.tensor(1e-6), mad)  # 避免 MAD 为零的情况
    
    # 3. 计算标准化偏差
    u = (samples - center) / mad

    # 4. 计算 Huber 损失的权重
    # 对于 |u| <= c，使用平方损失；对于 |u| > c，使用线性损失
    weights = torch.where(torch.abs(u) <= c, 1, c / torch.abs(u))

    # 5. 计算加权均值
    weighted_sum = torch.sum(weights * samples, dim=dim)
    weight_sum = torch.sum(weights, dim=dim)
    huber_mean = weighted_sum / weight_sum
    return huber_mean