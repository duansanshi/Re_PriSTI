import pytorch_lightning as pl
from main_model_UfoPri import PriSTI_aqi36
import torch
import torch.nn.functional as F
import torch.nn as nn
# class OutputNormalizeAdapter(nn.Module):
#     def __init__(self):
#         super(OutputNormalizeAdapter, self).__init__()
#         # 使用 tanh 函数前向传播
#         self.tanh = nn.Tanh()

#     def forward(self, x):
#         # 先通过 tanh 映射到 0 到 1
#         tanh_output = self.tanh(x)
#         normalized_x = torch.clamp(tanh_output,min=0.0,max=1.0)
#         return normalized_x
    
class OutputNormalizeAdapter(nn.Module):
    def __init__(self):
        super(OutputNormalizeAdapter, self).__init__()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 使用 Sigmoid 函数将x的值归一化到0和1之间
        normalized_x = self.sigmoid(x)
        return normalized_x
    
# class OutputNormalizeAdapter(nn.Module):
#     def __init__(self):
#         super(OutputNormalizeAdapter, self).__init__()
#         # 无需初始化额外的层或参数，因为我们将直接应用数学变换

#     def forward(self, x):
#         # 使用 tanh 函数将 x 的值映射到 -1 和 1 之间
#         tanh_x = torch.tanh(x)
#         # 应用线性变换将 -1 到 1 的范围映射到 0 到 1
#         normalized_x = (tanh_x + 1) / 2
#         return normalized_x

# class OutputNormalizeAdapter(nn.Module):
#     def __init__(self):
#         super(OutputNormalizeAdapter, self).__init__()
#         # 无需初始化额外的层或参数，因为我们将直接应用数学变换

#     def forward(self, x):
#         normalized_x = torch.clamp(x,min=0.0,max=1.0)
#         return normalized_x

class UfoPriLightningModule(pl.LightningModule):
    def __init__(self,config,device,target_dim=36,seq_len=36):
        super().__init__()
        self.generator = PriSTI_aqi36(config,device,target_dim,seq_len)
        self.discriminator = PriSTI_aqi36(config,device,target_dim,seq_len)
        self.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/aqi36/model.pth"))
        self.discriminator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/aqi36/model.pth"))
        self.factor_KL = 5.0
        self.automatic_optimization = False
        self.step_counter = 0 
        self.adapter = OutputNormalizeAdapter()

    def on_epoch_start(self):
        self.step_counter = 0  
    
    def training_step1(self,batch):
        pass

    def training_step(self, batch, batch_idx):
        opt_d,opt_g= self.optimizers()
        #Sample x0 : observed_data Condition:side_info,itp_info 
        (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            _,
            coeffs,
            cond_mask,
        ) = self.generator.process_data(batch)
        side_info = self.generator.get_side_info(observed_tp, cond_mask)
        itp_info = coeffs.unsqueeze(1)
        eval_mask = observed_mask - cond_mask
        num_eval = eval_mask.sum()
        #Sample t from Uniform(1,...T-1),which means sample t-1 from (0,.....T-2)
        B,K,L = observed_data.shape
        t = torch.randint(1,self.generator.num_steps,[B])
        t_minus1 = t-1

        #Get xt-1 from x0, get xt from xt-1
        alpha_t_minus1 = self.generator.alpha_torch[t_minus1] #实际上是alpha杠
        alpha_t = torch.from_numpy(self.generator.alpha_hat[t]).unsqueeze(1).unsqueeze(1) #实际上是普通的alpha(未经累乘的)
        alpha_t = alpha_t.to(observed_data.device)
        noise = torch.randn_like(observed_data)
        x_t_minus1 = (alpha_t_minus1**0.5)*observed_data + (1.0 - alpha_t_minus1)**0.5*noise
        noise1 = torch.randn_like(observed_data)
        x_t = (alpha_t**0.5)*x_t_minus1 + (1.0 - alpha_t)**0.5*noise1
        x_t = x_t.float()

        #Get xt-1' where q(xt-1|x0') x0'=G(xt,t,Condition)
        total_input = self.generator.set_input_to_diffmodel(x_t,observed_data,cond_mask)
        predicted_noise = self.generator.diffmodel(total_input,t,side_info,itp_info,cond_mask)
        coeff1 = (1/self.generator.alpha_hat[t])**0.5
        coeff1 = torch.from_numpy(coeff1).unsqueeze(1).unsqueeze(1).float().to(self.device)
        coeff2 = (1.0-self.generator.alpha_hat[t])/(1.0-self.generator.alpha[t])**0.5
        coeff2 = torch.from_numpy(coeff2).unsqueeze(1).unsqueeze(1).float().to(self.device)
        x_t_minus1_partial = coeff1*(x_t-coeff2*predicted_noise)
        noise2 = torch.randn_like(x_t)
        sigma = (
                    (1.0 - self.generator.alpha[t - 1]) / (1.0 - self.generator.alpha[t]) * self.generator.beta[t]
                    ) **0.5
        sigma = torch.from_numpy(sigma).unsqueeze(1).unsqueeze(1).float().to(self.device)
        x_t_minus1_partial += sigma*noise2
        x_t_minus1_partial = x_t_minus1_partial

        #reconstruction of noise of xt
        c1 = torch.from_numpy((self.generator.alpha_hat[t]*(1.0-self.generator.alpha[t-1]))**0.5).unsqueeze(1).unsqueeze(1).float().to(self.device)
        c2 = torch.from_numpy((1.0-self.generator.alpha_hat[t])**0.5).unsqueeze(1).unsqueeze(1).float().to(self.device)
        c3 = torch.from_numpy((1.0-self.generator.alpha[t])**0.5).unsqueeze(1).unsqueeze(1).float().to(self.device)
        noise_true = (c1*noise + (c2*noise1))/c3

        

        #Get G/D loss max D min G
        total_input_tminus1 = self.discriminator.set_input_to_diffmodel(x_t_minus1,observed_data,cond_mask)
        total_input_tminus1_partial = self.discriminator.set_input_to_diffmodel(x_t_minus1_partial,observed_data,cond_mask)
        
        print("True label")
        print(self.adapter(self.discriminator.diffmodel(total_input_tminus1,side_info,t-1,itp_info,cond_mask))*eval_mask)
        print("False label")
        print(self.adapter(self.discriminator.diffmodel(total_input_tminus1_partial,side_info,t-1,itp_info,cond_mask))*eval_mask)
        # print(num_eval==0)
        
        epsilon = 1e-8
        
        loss_D = -(torch.log(self.adapter(self.discriminator.diffmodel(total_input_tminus1,side_info,t-1,itp_info,cond_mask))+epsilon) + 
                    torch.log(1.0-self.adapter(self.discriminator.diffmodel(total_input_tminus1_partial,side_info,t-1,itp_info,cond_mask)))+epsilon)*eval_mask
        loss_D = loss_D.sum()/ (num_eval if num_eval > 0 else 1)
        # print("loss_D")
        # print(loss_D.item())
        self.log('loss_D', loss_D, on_step=True, on_epoch=True, prog_bar=True, logger=True)

        self.manual_backward(loss_D,retain_graph=True)
        opt_d.step()
        opt_d.zero_grad()

            

        # 如果当前 epoch 大于 0，则更新生成器 G
        # if self.current_epoch > 0 :
        # loss_G = torch.log(1.0-self.adapter(self.discriminator.diffmodel(total_input_tminus1_partial,side_info,t-1,itp_info,cond_mask))+epsilon) + self.factor_KL*F.mse_loss(observed_data,x0_partial)
        Generator_adv_Loss = -torch.log(self.adapter(self.discriminator.diffmodel(total_input_tminus1_partial,side_info,t-1,itp_info,cond_mask))+epsilon)*eval_mask
        KL_Loss = self.factor_KL*F.mse_loss(noise_true,predicted_noise)*eval_mask
        loss_G = Generator_adv_Loss + KL_Loss
        loss_G = loss_G.sum()/ (num_eval if num_eval > 0 else 1)
        self.log('loss_G', loss_G, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log('KL_Loss',KL_Loss.sum()/(num_eval if num_eval > 0 else 1), on_step=True, on_epoch=True, prog_bar=True, logger=True)

        self.manual_backward(loss_G)
        opt_g.step()
        opt_g.zero_grad()

            
        
        
        # loss_G = torch.log(1.0-self.adapter(self.discriminator.diffmodel(total_input_tminus1_partial,side_info,t-1,itp_info,cond_mask))) + self.factor_KL*F.mse_loss(observed_data,x0_partial)
        # loss_G = loss_G.sum()
        # self.log('loss_G', loss_G, on_step=True, on_epoch=True, prog_bar=True, logger=True)

        # self.manual_backward(loss_G)
        # opt_g.step()
        # opt_g.zero_grad()
        # if self.current_epoch > 0 :
        return {
        'loss_D':loss_D,
        'loss_G':loss_G
                        }
        # return loss_D
        # if optimizer_idx == 0:
        #     # 目标输出为1对应真实样本
        #     real_loss = F.mse_loss(
        #         self.discriminator.diffmodel(total_input_tminus1, side_info, t-1, itp_info, cond_mask),
        #         torch.ones_like(observed_data)
        #     )
        #     # 目标输出为0对应生成样本
        #     fake_loss = F.mse_loss(
        #         self.discriminator.diffmodel(total_input_tminus1_partial, side_info, t-1, itp_info, cond_mask),
        #         torch.zeros_like(observed_data)
        #     )
        #  # 总损失为两者之和
        #     loss_D = real_loss + fake_loss
        #     #self.log('loss_D', loss_D, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        #     return loss_D

        # if optimizer_idx == 1:
        #     # 生成样本应被判别器判断为真实样本（1），这里使用MSE损失
        #     fake_loss = F.mse_loss(
        #         self.discriminator.diffmodel(total_input_tminus1_partial, side_info, t-1, itp_info, cond_mask),
        #         torch.ones_like(observed_data)
        #     )
        #     # 添加生成器质量损失
        #     quality_loss = self.factor_KL * F.mse_loss(observed_data, x0_partial)
        #     # 总损失为两者之和
        #     loss_G = fake_loss + quality_loss
        #     #self.log('loss_G', loss_G, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        #     return loss_G
    def validation_step(self, batch, batch_idx):
        (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            _,
            coeffs,
            cond_mask,
        ) = self.generator.process_data(batch)
        side_info = self.generator.get_side_info(observed_tp, cond_mask)
        itp_info = coeffs.unsqueeze(1)
        eval_mask = observed_mask - cond_mask
        num_eval = eval_mask.sum()
        B,K,L = observed_data.shape

        loss_sum = 0
        for i in range(self.generator.num_steps):
            t = (torch.ones(B)*i).long().to(self.device)
            # Generate noise and create noisy data
            noise = torch.randn_like(observed_data)
            noisy_data = (self.generator.alpha_torch[t] ** 0.5) * observed_data + (1.0 - self.generator.alpha_torch[t]) ** 0.5 * noise
            total_input = self.generator.set_input_to_diffmodel(noisy_data, observed_data, cond_mask)
            predicted_noise = self.generator.diffmodel(total_input,t, side_info,  itp_info, cond_mask)  
            loss = (predicted_noise-noise)**2*eval_mask
            loss_sum += loss.sum().item()/ (num_eval if num_eval > 0 else 1)
        self.log("valid_loss",loss_sum/self.generator.num_steps)
        
        return loss_sum/self.generator.num_steps



    def configure_optimizers(self):
        optimizer_D = torch.optim.Adam(self.discriminator.parameters(), lr=0.001, betas=(0.5, 0.999))
        optimizer_G = torch.optim.Adam(self.generator.parameters(), lr=0.001, betas=(0.5, 0.999))
        return optimizer_D, optimizer_G
