import pytorch_lightning 
import torch
import pytorch_lightning as pl
from main_model_UfoPri import PriSTI_aqi36
from main_model_itp import PriSTI_aqi36
import torch
import torch.nn.functional as F
import torch.nn as nn
import pickle
import numpy as np
import matplotlib.pyplot as plt
import random
from robust_estimate import *
import time
from  utils import gen_mask
#import ot



class AqiLightningModule(pl.LightningModule):
    def __init__(self,guide_model,config,device,target_dim=36,seq_len=36):
        super().__init__()
        path = "/home/duanlei/AccPriSTI/data/pm25/pm25_meanstd.pk"
        with open(path, "rb") as f:
            self.train_mean, self.train_std = pickle.load(f)
        self.model = PriSTI_aqi36(config,device,target_dim,seq_len)
        self.model.load_state_dict(torch.load("/home/duanlei/AccPriSTI/save/aqi36/model.pth"))
        self.guide_model = guide_model
        self.n_samples = 100
        #self.freeze_guide_model()

  
    def freeze_guide_model(self):
        """冻结教师模型的所有参数"""
        for param in self.guide_model.parameters():
            param.requires_grad = False

    def on_epoch_start(self):
        self.step_counter = 0  


    def training_step(self, batch, batch_idx):
        print("training")
        (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            _,
            coeffs,
            cond_mask,
            rank_of_cond_mask
        ) = self.model.process_data(batch)
        
        B,K,L = observed_data.size()
        side_info = self.guide_model.get_side_info(observed_tp, cond_mask)
        itp_info = coeffs.unsqueeze(1)
        eval_mask = observed_mask - cond_mask
        num_eval = eval_mask.sum()
        x_T = torch.randn_like(observed_data)
        diff_input = ((1-cond_mask)*x_T).unsqueeze(1)
        guided_info = self.guide_model.diffmodel(diff_input,torch.tensor([self.guide_model.num_steps-1]).to(self.device),side_info,itp_info,cond_mask) #(B,K,L)
        guided_info = guided_info*(1-cond_mask) + observed_data*cond_mask
        guided_info = guided_info.unsqueeze(1) #(B,1,K,L)

        t = torch.randint(0, self.model.num_steps, [B]).to(self.device)
        current_alpha = self.model.alpha_torch[t]  # (B,1,1)
        noise = torch.randn_like(observed_data)
        noisy_data = (current_alpha ** 0.5) * observed_data + (1.0 - current_alpha) ** 0.5 * noise
        total_input = self.model.set_input_to_diffmodel(noisy_data, observed_data, cond_mask)
        predicted = self.model.diffmodel(total_input,torch.tensor(t),side_info,guided_info,cond_mask)
  
        loss = ((torch.abs(predicted-noise)**2)*eval_mask).sum()/num_eval
        self.log("train_loss",loss,prog_bar=True,on_epoch=True)
        return loss
     
    
    def validation_step(self, batch, batch_idx):
        print("validation")
        # 1. Unpack and process validation data
        (
            observed_data,          # Observed data tensor (B, K, L)
            observed_mask,          # Mask for observed data
            observed_tp,            # Time points
            gt_mask,                # Ground truth mask
            for_pattern_mask,       # Pattern mask
            _,                      # Placeholder
            coeffs,                 # Coefficients for interpolation
            cond_mask,              # Conditional mask
            rank_of_cond_mask       # Rank of conditional mask
        ) = self.guide_model.process_data(batch)
        
        # 2. Extract dimensions and prepare auxiliary information
        B, K, L = observed_data.size()                          # Batch size, channels, length
        side_info = self.guide_model.get_side_info(observed_tp, cond_mask)  # Side information
        itp_info = coeffs.unsqueeze(1)                          # Interpolation info (B, 1, ...)
        eval_mask = observed_mask - cond_mask                   # Evaluation mask
        num_eval = eval_mask.sum()                              # Number of evaluation points
        
        # 3. Generate initial noise and diffusion input
        x_T = torch.randn_like(observed_data)                   # Random noise with same shape as data
        diff_input = ((1 - cond_mask) * x_T).unsqueeze(1)       # Masked noise input (B, 1, K, L)
        
        # 4. Compute guided information using the guide model
        guided_info = self.guide_model.diffmodel(
            diff_input, 
            torch.tensor([self.guide_model.num_steps - 1]).to(self.device),  # Last time step
            side_info, 
            itp_info, 
            cond_mask
        )  # Output shape: (B, K, L)
        guided_info = guided_info * (1 - cond_mask) + observed_data * cond_mask  # Combine with observed data
        guided_info = guided_info.unsqueeze(1)                  # Shape: (B, 1, K, L)
        
        # 5. Compute validation loss over all time steps
        loss_sum = 0
        for t in range(self.model.num_steps):                         # Iterate over all time steps
            # Generate noise and noisy data for current time step
            current_alpha = self.model.alpha_torch[t]           # Alpha value for time t (1, 1, 1)
            noise = torch.randn_like(observed_data)             # Random noise
            noisy_data = (current_alpha ** 0.5) * observed_data + (1.0 - current_alpha) ** 0.5 * noise  # Noisy data
            
            # Prepare input for the diffusion model
            total_input = self.model.set_input_to_diffmodel(noisy_data, observed_data, cond_mask)
            
            # Get model prediction
            predicted = self.model.diffmodel(
                total_input, 
                torch.tensor([t]).to(self.device),              # Current time step
                side_info, 
                guided_info, 
                cond_mask
            )
            
            # Compute loss for current time step
            loss = ((torch.abs(predicted - noise) ** 2) * eval_mask).sum() / num_eval
            loss_sum += loss.detach()                           # Accumulate detached loss
        
        # 6. Calculate average validation loss
        val_loss = loss_sum / self.model.num_steps                    # Average over all time steps
        
        # 7. Log the validation loss
        self.log("val_loss", val_loss, prog_bar=True, on_epoch=True)
        
        return val_loss

    
    
    def configure_optimizers(self):
        # 定义优化器
        optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=1e-3, 
            betas=(0.9, 0.999),
            #weight_decay=0.001
        ) 
        #optimizer = torch.optim.Adam(w)
        # 定义学习率线性衰减的 lambda 函数
        lr_lambda = lambda epoch: 1 - epoch / 200
        # 创建学习率调度器
        #scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
        #scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=self.epoch/10, gamma=0.5)
        # 返回优化器和调度器
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch'
            }
        }
    
    def on_test_start(self):
        self.total_mae = 0
        self.total_mse = 0
        self.total_mre = 0
        self.evalpoints_total = 0
        self.total_time = 0
        self.test_start_time = time.time()  # 记录测试开始时间

    def test_step(self,batch,batch_idx):
        print("testing")
        scaler = torch.from_numpy(self.train_std).to(self.device).float()
        mean_scaler = torch.from_numpy(self.train_mean).to(self.device).float()
        (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            _,
            cut_length,
            coeffs,
            _,
            rank_of_cond_mask
        ) = self.model.process_data(batch)

        with torch.no_grad():
          
            cond_mask = gt_mask
            target_mask = observed_mask - cond_mask
            side_info = self.model.get_side_info(observed_tp, cond_mask)
            side_info = self.guide_model.get_side_info(observed_tp, cond_mask)  # Side information
            itp_info = coeffs.unsqueeze(1)                          # Interpolation info (B, 1, ...)
            
            # 3. Generate initial noise and diffusion input
            x_T = torch.randn_like(observed_data)                   # Random noise with same shape as data
            diff_input = ((1 - cond_mask) * x_T).unsqueeze(1)       # Masked noise input (B, 1, K, L)
            
            # 4. Compute guided information using the guide model
            guided_info = self.guide_model.diffmodel(
                diff_input, 
                torch.tensor([self.guide_model.num_steps - 1]).to(self.device),  # Last time step
                side_info, 
                itp_info, 
                cond_mask
            )  # Output shape: (B, K, L)
            guided_info = guided_info * (1 - cond_mask) + observed_data * cond_mask  # Combine with observed data
            guided_info = guided_info.unsqueeze(1)                  # Shape: (B, 1, K, L)
            for i in range(1):
                samples = self.impute(observed_data, cond_mask, side_info, self.n_samples, itp_info)
                #samples = self.DDIMimpute(observed_data, cond_mask, side_info, self.n_samples, guided_info,consis_flag=1,phased_flag=1,observed_mask=observed_mask)
             
              
                for i in range(len(cut_length)):  # to avoid double evaluation
                    target_mask[i, ..., 0 : cut_length[i].item()] = 0

                samples = samples.permute(0,1,3,2).to(self.device) #(B,n_samples,L,K)
              
                
                c_target = observed_data.permute(0,2,1)
                eval_points = target_mask.permute(0,2,1)
                observed_points = observed_mask.permute(0,2,1)

                #使用 eval_points 掩码选择对应位置的样本值
                selected_samples = samples * eval_points.unsqueeze(1)  # (B, n_samples, L, K)
        
            

                samples_median = samples.median(dim=1).values
                final_sample = samples_median
           
    


                self.test_end_time = time.time()  # 记录测试结束时间
                self.test_duration = self.test_end_time - self.test_start_time  # 计算耗时


                mae_current = (
                    torch.abs((final_sample-c_target)*eval_points)
                )*scaler
                mae_current_coeff = (
                    torch.abs((coeffs.permute(0,2,1)-c_target)*eval_points)
                )*scaler
                mse_current = (
                    ((final_sample-c_target)*eval_points)**2
                )*(scaler**2)
                # 计算 MRE (Mean Relative Error)
        
                mre_current = (
                    torch.abs(((final_sample*scaler) - (c_target*scaler))) / ((torch.abs(c_target)*scaler)+mean_scaler + 1e-8)  # 避免除以零
                ) * eval_points
                
      
            self.total_mae += mae_current.sum().item()
            self.total_mse += mse_current.sum().item()
            self.total_mre += mre_current.sum().item()
            self.evalpoints_total += eval_points.sum().item()


    def on_test_epoch_end(self):
        
        
        print(self.evalpoints_total)
        MAE = self.total_mae / self.evalpoints_total
        MSE = self.total_mse / self.evalpoints_total
        MRE = self.total_mre / self.evalpoints_total
        
        # logs
        self.log('test_MAE', MAE)
        self.log('test_MSE', MSE)
        self.log('test_MRE', MRE)
        self.log('test_duration', self.test_duration)  # 记录耗时

        self.MAE = MAE
        self.MSE = MSE
        self.MRE = MRE

        print(f"Test Set Average MAE: {MAE}")
        print(f"Test Set Average MSE: {MSE}")
        print(f"Test Set Average MRE: {MRE}")
        print(f"Test Set Total Duration: {self.test_duration:.2f} seconds")  # 打印总耗时
        pass

    def  DDIMimpute(self, observed_data, cond_mask, side_info, n_samples,itp_info,consis_flag,phased_flag,observed_mask=None):
       
        DDIM_seq1 =  [99, 85, 81, 41, 40, 25, 10]
        DDIM_seq2 = DDIM_seq1[1:]
        DDIM_seq2.append(0)
        
        

        B, K, L = observed_data.shape
        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)


        for i in range(n_samples):
         
            current_sample = torch.randn_like(observed_data)      
        
            if consis_flag:
                scale = [1 for i in range(1000)] 
            else:
                scale = [0 for i in range(1000)]
            for s in range(0,len(DDIM_seq1)):
                if s <= -1:
                    t_minus1 = DDIM_seq2[s]
                    t_minus1 = torch.tensor(t_minus1)
                    tminus1_low_idx = torch.floor(t_minus1).long()
                    tminus1_high_idx = torch.ceil(t_minus1).long()
                    alpha_tminus1_low = self.model.alpha_torch[tminus1_low_idx]
                    alpha_tminus1_high = self.model.alpha_torch[tminus1_high_idx]
                    alpha_tminus1 = alpha_tminus1_low + (alpha_tminus1_high-alpha_tminus1_low)*(t_minus1-tminus1_low_idx)
                    noise = torch.randn_like(observed_data)
                    current_sample = (alpha_tminus1**0.5)*itp_info.squeeze(1) + (1-alpha_tminus1)**0.5*noise
                else:
                    t = DDIM_seq1[s]
                    t_minus1 = DDIM_seq2[s]
                    t = torch.tensor(t)  # 如果 t 不是一个 tensor，先将它转换为 tensor
                    t_minus1 = torch.tensor(t_minus1)

                    t_low_idx = torch.floor(t).long()
                    t_high_idx = torch.ceil(t).long()
                    alpha_t_low = self.model.alpha_torch[t_low_idx]
                    alpha_t_high = self.model.alpha_torch[t_high_idx]
                    alpha_t = alpha_t_low + (alpha_t_high-alpha_t_low)*(t-t_low_idx)

                    tminus1_low_idx = torch.floor(t_minus1).long()
                    tminus1_high_idx = torch.ceil(t_minus1).long()
                    alpha_tminus1_low = self.model.alpha_torch[tminus1_low_idx]
                    alpha_tminus1_high = self.model.alpha_torch[tminus1_high_idx]
                    alpha_tminus1 = alpha_tminus1_low + (alpha_tminus1_high-alpha_tminus1_low)*(t_minus1-tminus1_low_idx)
                    
                    diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                    predicted = self.model.diffmodel(diff_input,torch.tensor(t).to(self.device), side_info, itp_info,cond_mask)  
                    X0_t = (current_sample-predicted*((1-alpha_t)**0.5))/(alpha_t**0.5)
      

                    eta_star = (1 - alpha_tminus1)**0.5/((1-(alpha_t/alpha_tminus1))*((1-alpha_tminus1)/(1-alpha_t)))**0.5
                    eta = eta_star*scale[s]

                    c1 = (
                            eta * ((1-(alpha_t/alpha_tminus1))*((1-alpha_tminus1)/(1-alpha_t)))**0.5
                    )
                    c2 = max(0,((1 - alpha_tminus1) - c1**2)**0.5)
                    noise = torch.randn_like(current_sample)                     
                    x_tminus1 = (alpha_tminus1**0.5)*X0_t + c2*predicted + c1*noise
                              
               
                    if phased_flag:
                        if t_minus1 > 25:
                            current_sample = x_tminus1
                        else :
                            current_sample = X0_t
                    else:
                        if t_minus1 > 0:
                            current_sample = x_tminus1
                      
                        else :
                            current_sample = X0_t
            imputed_samples[:, i] = current_sample.detach()
        return imputed_samples
    
    def impute(self, observed_data, cond_mask, side_info, n_samples, itp_info):
        B, K, L = observed_data.shape

        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)

        for i in range(n_samples):
            # generate noisy observation for unconditional model
            

            current_sample = torch.randn_like(observed_data)

            for t in range(self.model.num_steps - 1, -1, -1):
      
   
                diff_input = ((1 - cond_mask) * current_sample).unsqueeze(1)  # (B,1,K,L)
                predicted = self.model.diffmodel(diff_input, torch.tensor([t]).to(self.device), side_info,  itp_info, cond_mask)

                coeff1 = 1 / self.model.alpha_hat[t] ** 0.5
                coeff2 = (1 - self.model.alpha_hat[t]) / (1 - self.model.alpha[t]) ** 0.5
                current_sample = coeff1 * (current_sample - coeff2 * predicted)

                if t > 0:
                    noise = torch.randn_like(current_sample)
                    sigma = (
                        (1.0 - self.model.alpha[t - 1]) / (1.0 - self.model.alpha[t]) * self.model.beta[t]
                    ) ** 0.5
                    current_sample += sigma * noise

            imputed_samples[:, i] = current_sample.detach()
        return imputed_samples
    
    def compute_transport_cost(self,observed_data,sample):
        B = observed_data.size(0)
        ob_data_fft = torch.fft.rfft(observed_data)
        sample_fft = torch.fft.rfft(sample)
        dropout = nn.Dropout(p=0.1)
        M = (dropout(((ob_data_fft.flatten(1)[:,None,:])-(sample_fft.flatten(1)[None,:,:])).abs())).sum(-1)
        M = M/M.max()
        a,b = torch.ones((B,),device=self.device)/B,torch.ones((B,),device=self.device)/B
        pi = ot.unbalanced.mm_unbalanced(a,b,M,reg_m=1.0,c=None,reg=0,div='kl',G0=None,numItermax=1000,stopThr=1e-9).detach()
        return (pi*M).sum()