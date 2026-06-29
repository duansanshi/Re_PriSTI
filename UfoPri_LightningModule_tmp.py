import pytorch_lightning as pl
from main_model_UfoPri import PriSTI_aqi36
import torch
import torch.nn.functional as F
import torch.nn as nn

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
#         normalized_x = torch.clamp(x,min=0.01,max=0.99)
#         return normalized_x

class UfoPriLightningModule(pl.LightningModule):
    def __init__(self,config,device,target_dim=36,seq_len=36):
        super().__init__()
        self.generator = PriSTI_aqi36(config,device,target_dim,seq_len)
        self.discriminator = PriSTI_aqi36(config,device,target_dim,seq_len)
        self.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/pm25_outsample_20240807_025838/tmp_model189.pth"))
        self.discriminator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/pm25_outsample_20240807_025838/tmp_model189.pth"))
        self.factor_KL = 1.0
        self.automatic_optimization = False
        self.step_counter = 0 
        self.skipping_steps = 10
        self.adapter = OutputNormalizeAdapter()

    def on_epoch_start(self):
        self.step_counter = 0  
    
    def training_step1(self,batch):
        pass

    def training_step(self, batch, batch_idx):
        # if self.current_epoch == 0:
        #     return None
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
        t_minus1 = torch.clamp(t - self.skipping_steps, min=0)


        #Get xt-1 from x0, get xt from xt-1
        alpha_t_minus1 = self.generator.alpha_torch[t_minus1] #实际上是alpha杠
        noise = torch.randn_like(observed_data)
        x_t_minus1 = (alpha_t_minus1**0.5)*observed_data + (1.0 - alpha_t_minus1)**0.5*noise

        alpha_t = self.generator.alpha_torch[t] #实际上是alpha杠
        noise1 = torch.randn_like(observed_data)
        x_t = (alpha_t/alpha_t_minus1)**0.5*x_t_minus1 + (1.0-(alpha_t/alpha_t_minus1))**0.5*noise1


        #Get xt-1' where q(xt-1|x0') x0'=G(xt,t,Condition)
        total_input = self.generator.set_input_to_diffmodel(x_t,observed_data,cond_mask)
        x0_partial = self.generator.diffmodel(total_input,t,side_info,itp_info,cond_mask)
        noise2 = torch.randn_like(observed_data)
        x_t_minus1_partial = (alpha_t_minus1**0.5)*x0_partial + (1.0 - alpha_t_minus1)**0.5*noise2

        #Get G/D loss max D min G
        total_input_tminus1 = self.discriminator.set_input_to_diffmodel(x_t_minus1,observed_data,cond_mask)
        total_input_tminus1_partial = self.discriminator.set_input_to_diffmodel(x_t_minus1_partial,observed_data,cond_mask)
        
        # print("True label")
        # print(self.adapter(self.discriminator.diffmodel(total_input_tminus1,side_info,t_minus1,itp_info,cond_mask))*eval_mask)
        # print("False label")
        # print(self.adapter(self.discriminator.diffmodel(total_input_tminus1_partial,side_info,t_minus1,itp_info,cond_mask))*eval_mask)


        D_real = self.discriminator.diffmodel(total_input_tminus1,side_info,t_minus1,itp_info,cond_mask)
        D_fake = self.discriminator.diffmodel(total_input_tminus1_partial,side_info,t_minus1,itp_info,cond_mask)
        loss_D = F.softplus(-D_real)*eval_mask + F.softplus(D_fake)*eval_mask
        loss_D = loss_D.sum()/ (num_eval if num_eval > 0 else 1)
        # print("loss_D")
        # print(loss_D.item())
        self.log('loss_D', loss_D, on_step=True, on_epoch=True, prog_bar=True, logger=True)

        self.manual_backward(loss_D,retain_graph=True)
        opt_d.step()
        opt_d.zero_grad()

             

        # 如果当前 epoch 大于 0，则更新生成器 G
        
        # loss_G = torch.log(1.0-self.adapter(self.discriminator.diffmodel(total_input_tminus1_partial,side_info,t-1,itp_info,cond_mask))+epsilon) + self.factor_KL*F.mse_loss(observed_data,x0_partial)
        output = self.discriminator.diffmodel(total_input_tminus1_partial,side_info,t_minus1,itp_info,cond_mask)
        Generator_adv_Loss = F.softplus(-output)*eval_mask
        KL_Loss = self.factor_KL*F.mse_loss(observed_data,x0_partial)*eval_mask
        print(KL_Loss)
        loss_G = Generator_adv_Loss + KL_Loss
        loss_G = loss_G.sum()/ (num_eval if num_eval > 0 else 1)
        self.log('loss_G', loss_G, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log('KL_Loss',KL_Loss.sum()/(num_eval if num_eval > 0 else 1), on_step=True, on_epoch=True, prog_bar=True, logger=True)

        self.manual_backward(loss_G)
        opt_g.step()
        opt_g.zero_grad()

            

        return {
        'loss_D':loss_D,
        'loss_G':loss_G
                        }
    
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
            i_partial = max(0,i-self.skipping_steps)
            t_minus1 = (torch.ones(B)*i_partial).long().to(self.device)
            print(t)
            print(t_minus1)

            #Get xt-1 from x0, get xt from xt-1
            alpha_t_minus1 = self.generator.alpha_torch[t_minus1] #实际上是alpha杠
            noise = torch.randn_like(observed_data)
            x_t_minus1 = (alpha_t_minus1**0.5)*observed_data + (1.0 - alpha_t_minus1)**0.5*noise

            alpha_t = self.generator.alpha_torch[t] #实际上是alpha杠
            noise1 = torch.randn_like(observed_data)
            x_t = (alpha_t/alpha_t_minus1)**0.5*x_t_minus1 + (1.0-(alpha_t/alpha_t_minus1))**0.5*noise1

            total_input_x_t = self.generator.set_input_to_diffmodel(x_t, observed_data, cond_mask)
            x0_partial = self.generator.diffmodel(total_input_x_t, t, side_info, itp_info, cond_mask) 
            noise2 = torch.randn_like(observed_data)
            xt_minu1_partial = (alpha_t_minus1**0.5)*x0_partial + (1.0 - alpha_t_minus1)**0.5*noise2

            loss = (xt_minu1_partial-x_t_minus1)**2*eval_mask
            loss_sum += loss.sum().item()/ (num_eval if num_eval > 0 else 1)
        self.log("valid_loss",loss_sum/self.generator.num_steps)
        
        return loss_sum/self.generator.num_steps
    def on_test_start(self):
        self.total_mae = 0
        self.total_mse = 0
        self.evalpoints_total = 0

    def test_step(self,batch,batch_idx):
        (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            _,
            cut_length,
            coeffs,
            _,
        ) = self.generator.process_data(batch)

        with torch.no_grad():
            cond_mask = gt_mask
            target_mask = observed_mask - cond_mask
            side_info = self.generator.get_side_info(observed_tp, cond_mask)
            itp_info = coeffs.unsqueeze(1)
            samples = self.skipping_impute(observed_data, cond_mask, side_info, 10, itp_info)

            for i in range(len(cut_length)):  # to avoid double evaluation
                target_mask[i, ..., 0 : cut_length[i].item()] = 0

            samples = samples.permute(0,1,3,2).to(self.device)
            c_target = observed_data.permute(0,2,1)
            eval_points = target_mask.permute(0,2,1)
            observed_points = observed_mask.permute(0,2,1)

            samples_median = samples.median(dim=1)

            mae_current = (
                torch.abs((samples_median.values-c_target)*eval_points)
            )
            mse_current = (
                ((samples_median.values-c_target)*eval_points)**2
            )
            self.total_mae += mae_current.sum().item()
            self.total_mse += mse_current.sum().item()
            self.evalpoints_total += eval_points.sum().item()
        
    def on_test_epoch_end(self):
            MAE = self.total_mae/self.evalpoints_total
            MSE = self.total_mse/self.evalpoints_total

            #logs
            self.log('test_MAE',MAE)
            self.log('test_MSE',MSE)

            
            print(f"Test Set Average MAE: {MAE}")
            print(f"Test Set Average MSE: {MSE}")


    def configure_optimizers(self):
        optimizer_D = torch.optim.Adam(self.discriminator.parameters(), lr=0.001, betas=(0.5, 0.999))
        optimizer_G = torch.optim.Adam(self.generator.parameters(), lr=0.001, betas=(0.5, 0.999))
        return optimizer_D, optimizer_G

    def skipping_impute(self,observed_data,cond_mask,side_info,n_samples,itp_info):
        B,K,L = observed_data.shape

        imputed_samples = torch.zeros(B,n_samples,K,L)

        for i in range(n_samples):
            current_sample = torch.randn_like(observed_data)

            t = self.generator.num_steps-1
            while t > 0:
                t_minus1 = max(0,t - self.skipping_steps)
                diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                predicted_x0 = self.generator.diffmodel(diff_input,torch.tensor([t]).to(self.device),side_info,itp_info,cond_mask)
                noise = torch.randn_like(current_sample)
                alpha_t_minus1 = self.generator.alpha_torch[t_minus1] #实际上是alpha杠
                xt_minus1 = (alpha_t_minus1**0.5)*predicted_x0 + (1.0 - alpha_t_minus1)**0.5*noise
                current_sample = xt_minus1
                t -= self.skipping_steps
            imputed_samples[:,i] = current_sample.detach()
        return imputed_samples