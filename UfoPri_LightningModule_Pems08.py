####################################
from faststi_reference_sampler import (
    FastSTIReferenceSampler,
    FastSTIConfig,
    patch_continuous_diffusion_embedding,
)
########################################
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import pytorch_lightning as pl
from main_model_UfoPri import PriSTI_Pems08
import torch
import torch.nn.functional as F
import torch.nn as nn
import pickle
from robust_estimate import *
import time
from dpm_solver_pytorch import NoiseScheduleVP,model_wrapper,DPM_Solver

from thop import profile  # 确保已安装 thop: pip install thop

class OutputNormalizeAdapter(nn.Module):
    def __init__(self):
        super(OutputNormalizeAdapter, self).__init__()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 使用 Sigmoid 函数将x的值归一化到0和1之间
        normalized_x = self.sigmoid(x)
        return normalized_x
    


class UfoPriLightningModule(pl.LightningModule):
    def __init__(self,config,device,target_dim=36,seq_len=36,teacher_ckpt="/home/duanlei/data/AccPriSTI/save/PEMS08_point_20241108_205725/model.pth"):
        super().__init__()
        path = "/home/duanlei/data/AccPriSTI/data/PEMS08/pems08_meanstd.pk"
        with open(path, "rb") as f:
            self.train_mean, self.train_std = pickle.load(f)
        self.MAE = 0
        self.MSE = 0
        self.list1 = [49,42,35,27,13]
        self.randomness_list = [1,0,1,0]
        self.generator = PriSTI_Pems08(config,device,target_dim,seq_len)
        self.discriminator = PriSTI_Pems08(config,device,target_dim,seq_len)
        self.generator.load_state_dict(torch.load(teacher_ckpt))
        self.discriminator.load_state_dict(torch.load(teacher_ckpt))
        self.factor_KL = 1.0
        self.automatic_optimization = False
        self.step_counter = 0 
        self.skipping_steps = 10
        self.n_samples = 10
        self.noise_mode = "snr"
        self.adapter = OutputNormalizeAdapter()
        ######################################
        cfg = FastSTIConfig(
            train_steps=50,
            beta_schedule="quadratic",
            beta_start=1e-4,
            beta_end=0.2,
            accel_xi=(1e-4, 1e-3, 0.2, 0.3, 0.5, 0.9),
            # 如果你的模型训练时 timestep 是 0..T-1，而这里内部用 0..T，
            # 可以试试设成 -1
            time_shift_for_model=-1,
            # 若你的 backbone 内部已经单独注入了条件分支，可改成 "target_only"
            model_input_mode="target_only",
        )

        self.sampler = FastSTIReferenceSampler(
            model=self.generator.diffmodel,
            device=self.device,
            cfg=cfg,
        )
        ##############################################

    def on_epoch_start(self):
        #self.step_counter = 0  
        pass

    def training_step(self, batch, batch_idx):
        (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            cut_length,
            coeffs,
            cond_mask,
        ) = self.generator.process_data(batch)
        print(batch_idx)
        path = f"/home/duanlei/121/AccPriSTI/sample_easyKD_pems08/sample_{self.step_counter}.pt"
        #path = f"/home/duanlei/data/AccPriSTI/sample_pems08_ddpm/sample_{self.step_counter}.pt"
        side_info = self.generator.get_side_info(observed_tp, cond_mask)
        itp_info = coeffs.unsqueeze(1)
        eval_mask = observed_mask - cond_mask
        num_eval = eval_mask.sum()
        x_T = torch.randn_like(observed_data)
        diff_input = ((1-cond_mask)*x_T).unsqueeze(1)
        #samples = self.DDIMimpute(observed_data, cond_mask, side_info, 10, itp_info,eta=1)
        with torch.no_grad():  # 禁用梯度计算
            samples = self.impute(observed_data, cond_mask, side_info, 1, itp_info)
            samples_median = samples.median(dim=1).values
        data = {}

        # 将数据转换为torch.Tensor类型
        data['observed_data'] = torch.tensor(observed_data, dtype=torch.float32)  # 确保使用合适的dtype
        data['cond_mask'] = torch.tensor(cond_mask, dtype=torch.float32)  # 如果是掩码，使用bool类型可能更合适
        data['observed_tp'] = torch.tensor(observed_tp, dtype=torch.float32)
        data['observed_mask'] = torch.tensor(observed_mask, dtype=torch.float32)
        data['coeffs'] = torch.tensor(coeffs, dtype=torch.float32)
        data['teacher_sample'] = torch.tensor(samples_median, dtype=torch.float32)

        # 保存数据
        if(self.step_counter<20001):
            torch.save(data, path)

        self.step_counter += 1
    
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
            x0_partial = self.generator.diffmodel(total_input_x_t,t, side_info,  itp_info, cond_mask) 
            noise2 = torch.randn_like(observed_data)
            xt_minu1_partial = (alpha_t_minus1**0.5)*x0_partial + (1.0 - alpha_t_minus1)**0.5*noise2

            loss = (xt_minu1_partial-x_t_minus1)**2*eval_mask
            loss_sum += loss.sum().item()/ (num_eval if num_eval > 0 else 1)
        self.log("valid_loss",loss_sum/self.generator.num_steps)
        
        return loss_sum/self.generator.num_steps
    def on_test_start(self):
        self.total_mae = 0
        self.total_mse = 0
        self.total_mre = 0
        self.evalpoints_total = 0
        self.total_var = 0
        self.total_latency = 0 #记录总latency
        self.total_flops = 0 #记录总flops
        self.batch_count = 0 #记录总batch数量

    def test_step(self,batch,batch_idx):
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
        ) = self.generator.process_data(batch)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()  # 确保 GPU 状态同步
        with torch.no_grad():
            cond_mask = gt_mask
            target_mask = observed_mask - cond_mask
            side_info = self.generator.get_side_info(observed_tp, cond_mask)
            itp_info = coeffs.unsqueeze(1)
            

            start_event.record()
            #################################################
            # current_sample = torch.randn_like(observed_data)
            # diff_input = ((1 - cond_mask) * current_sample).unsqueeze(1)  # (B,1,K,L)
            # t = torch.tensor([1], dtype=torch.long).to(self.device)
            # predicted = self.generator.diffmodel(diff_input,torch.tensor([t]).to(self.device), side_info,  itp_info, cond_mask)
            # samples = predicted.unsqueeze(1)
            #################################################
            #samples = self.impute(observed_data, cond_mask, side_info, self.n_samples, itp_info)
            #samples = self.DDIMimpute(observed_data, cond_mask, side_info, self.n_samples, itp_info,eta=1)
            #################################################
            # samples = self.sampler.sample_order4(
            #         observed_data=observed_data,
            #         cond_mask=cond_mask.float(),
            #         side_info=side_info,
            #         n_samples=self.n_samples,
            #         itp_info=itp_info,
            #         accelerated=True,
            #     )
            # samples = self.sampler.sample_order2(
            #     observed_data=observed_data,
            #     cond_mask=cond_mask.float(),
            #     side_info=side_info,
            #     n_samples=self.n_samples,
            #     itp_info=itp_info,
            #     accelerated=True,
            # )
            ###########################################################
            #可视化
            out = self.DDIMimpute_with_trajectory(
                observed_data, cond_mask, side_info, self.n_samples, itp_info, eta=1,
                observed_mask=observed_mask,
            )
            samples = out["samples"]
            trajectories = out["trajectories"]
            ###########################################################
            end_event.record()
            
            if self.batch_count<9:
                    torch.cuda.synchronize()  # 等待 GPU 操作完成
                    batch_latency = start_event.elapsed_time(end_event) / 1000.0  # 转换为秒
                    self.total_latency += batch_latency
                    
            #################################################
            # 计算 FLOPS（针对 DDIMimpute）
            if self.batch_count == 0:  # 仅在第一个 batch 计算 FLOPS
                try:
                    # 估算 diffmodel 的 FLOPS
                    current_sample = torch.randn_like(observed_data)
                    diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                    
                    t = torch.tensor([1], dtype=torch.long).to(self.device)
                    
                    flops_per_diffmodel, _ = profile(
                        self.generator.diffmodel,
                        inputs=(diff_input,t,side_info, itp_info,cond_mask),
                        verbose=False
                    )
                    # DDIMimpute 循环次数
                    ddim_steps = 1 # len([49, 38, 24, 18, 17, 14, 5])
                    # 张量操作 FLOPS
                    B, K, L = observed_data.shape
                    #tensor_ops_flops = (9 * B * K * L + 10) * ddim_steps * self.n_samples
                    # 总 FLOPS
                    self.total_flops = (flops_per_diffmodel * ddim_steps * self.n_samples) #+ tensor_ops_flops
                except Exception as e:
                    print(f"Warning: FLOPS calculation failed: {e}")
                    self.total_flops = 0
            
                   
                #####################################################
            self.batch_count += 1 

            for i in range(len(cut_length)):  # to avoid double evaluation
                target_mask[i, ..., 0 : cut_length[i].item()] = 0
            #######################################
            #可视化
            if batch_idx < 10:   # 只画前几个 batch，避免太慢
                self.visualize_ddim_trajectory_2d_missing_only(
                    observed_data=observed_data,      # (B,K,L)
                    target_mask=target_mask,          # (B,K,L)
                    coeffs=coeffs,                    # (B,K,L)
                    samples=samples,                  # (B,n_samples,K,L)
                    trajectories=trajectories,
                    batch_idx=0,
                    show_sample_ids=(0,),             # 先只看一条最清楚
                    save_path=f"./pictures/ddim_traj_missing_only_pems08_batch_{batch_idx}.pdf",
                    title="TurboDTI-S1 Trajectory in 2D (Missing Only) - PEMS08"
                )
            #############################################

            samples = samples.permute(0,1,3,2).to(self.device)
            c_target = observed_data.permute(0,2,1)
            eval_points = target_mask.permute(0,2,1)
            observed_points = observed_mask.permute(0,2,1)


            #使用 eval_points 掩码选择对应位置的样本值
            selected_samples = samples * eval_points.unsqueeze(1)  # (B, n_samples, L, K)

            # 计算 n_samples 维度上的方差，即每个 (B, L, K) 位置的方差
            variance = selected_samples.var(dim=1, unbiased=False)  # (B, L, K)
            # print(variance)
         

            # 假设 samples 的形状为 [B, n, K, L]，你要对 dim=1 进行计算
            # biweight_mean = tukey_biweight(samples, dim=1,c=4.685,observed_data=observed_data)
            # final_sample = biweight_mean

            samples_median = samples.median(dim=1).values
            final_sample = samples_median
            
            # quantile_value = 0.75  # 选择25%分位数
            # samples_quantile = torch.quantile(samples, quantile_value, dim=1)
            #final_sample = samples_quantile        

            # 对 samples 的第一个维度（样本数）进行 Cauchy 损失估计
            # cauchy_mean = cauchy_biweight(samples, dim=1, c=4.685)
            # final_sample = cauchy_mean           

            # 对 samples 的第一个维度（样本数）进行 Fair 损失估计
            # fair_mean = fair_biweight(samples, dim=1, c=1.3998)
            # final_sample = fair_mean

            # 对 samples 的第一个维度（样本数）进行 Welsch 损失估计
            # welsch_mean = welsch_biweight(samples, dim=1, c=2.9846)
            # final_sample = welsch_mean

            # huber_mean = huber_estimator(samples,dim=1)
            # final_sample = huber_mean


            mae_current = (
                torch.abs((final_sample-c_target)*eval_points)
            )*scaler
            mse_current = (
                ((final_sample-c_target)*eval_points)**2
            )*(scaler**2)
            mre_current = (
                torch.abs(((final_sample*scaler) - (c_target*scaler))) / ((torch.abs(c_target)*scaler)+mean_scaler + 1e-8)  # 避免除以零
            ) * eval_points
 
            self.total_mae += mae_current.sum().item()
            self.total_mse += mse_current.sum().item()
            self.total_mre += mre_current.sum().item()
            
            self.total_var += variance.sum().item()
            self.evalpoints_total += eval_points.sum().item()
        
    def on_test_epoch_end(self):
            print(self.evalpoints_total)
            MAE = self.total_mae / self.evalpoints_total
            MSE = self.total_mse / self.evalpoints_total
            MRE = self.total_mre / self.evalpoints_total
            avg_latency = self.total_latency / (self.batch_count-1)  # 平均延迟（秒）
            flops = self.total_flops # 平均 FLOPS
            # # 将所有MRE值拼接成一个张量
            # all_mre = torch.cat(self.all_mre, dim=0)
            # all_mre_positions = torch.cat(self.all_mre_positions, dim=0)

            # # 筛选出MRE较小的位置（例如，选择MRE最小的10%）
            # threshold = torch.quantile(all_mre[all_mre_positions.bool()], 0.5)
            # small_mre = all_mre[(all_mre <= threshold) & (all_mre_positions.bool())]

            # # 计算这些较小MRE的平均值
            # avg_small_mre = small_mre.mean().item()


            # 打印和记录结果
            self.log('test_MAE', MAE)
            self.log('test_MSE', MSE)
            self.log('test_MRE', MRE)
            #self.log('test_avg_small_MRE', avg_small_mre)  # 记录较小MRE的平均值
            self.MAE = MAE
            self.MSE = MSE

            print(f"Test Set Average MAE: {MAE}")
            print(f"Test Set Average MSE: {MSE}")
            print(f"Test Set Average MRE: {MRE}")
            print(f"Test Set Average Latency: {avg_latency:.6f} seconds")
            print(f"Test Set Average FLOPS: {flops / 1e9:.6f} GFLOPS")  # 转换为 GFLOPS
    


    def configure_optimizers(self):
        optimizer_D = torch.optim.AdamW(
            self.discriminator.parameters(), 
            lr=0.0001, 
            betas=(0.0, 0.999)
        )
        optimizer_G = torch.optim.AdamW(
            self.generator.parameters(), 
            lr=0.0001, 
            betas=(0.9, 0.999)
        )
        return optimizer_D, optimizer_G
    def skipping_impute_epsilon(self,observed_data,cond_mask,side_info,n_samples,itp_info):
        B,K,L = observed_data.shape

        imputed_samples = torch.zeros(B,n_samples,K,L)
        
        for i in range(n_samples):
            # generate noisy observation for unconditional model
            if self.generator.is_unconditional == True:
                noisy_obs = observed_data
                noisy_cond_history = []
                for t in range(self.generator.num_steps):
                    noise = torch.randn_like(noisy_obs)
                    noisy_obs = (self.generator.alpha_hat[t] ** 0.5) * noisy_obs + self.generator.beta[t] ** 0.5 * noise
                    noisy_cond_history.append(noisy_obs * cond_mask)
            current_sample = torch.randn_like(observed_data)
            t = self.generator.num_steps-1
            while t > 0:
                t_minus1 = max(0,t - self.skipping_steps)
                if self.generator.is_unconditional == True:
                    diff_input = cond_mask * noisy_cond_history[t] + (1.0 - cond_mask) * current_sample
                    diff_input = diff_input.unsqueeze(1)  # (B,1,K,L)
                else:
                    if not self.generator.use_guide:
                        cond_obs = (cond_mask * observed_data).unsqueeze(1)
                        noisy_target = ((1 - cond_mask) * current_sample).unsqueeze(1)
                        diff_input = torch.cat([cond_obs, noisy_target], dim=1)  # (B,2,K,L)
                    else:
                        diff_input = ((1 - cond_mask) * current_sample).unsqueeze(1)  # (B,1,K,L)
                predicted_epsilon = self.generator.diffmodel(diff_input,torch.tensor([t]).to(self.device),side_info,itp_info,cond_mask)
                coeff1_t = 1/(self.generator.alpha_torch[t])**0.5
                coeff2_t = (1-self.generator.alpha_torch[t])**0.5
                x0_t_epsilon = coeff1_t*(current_sample-coeff2_t*predicted_epsilon)

                noise = torch.randn_like(current_sample)
                if t_minus1 > 10 :
                    alpha_t_minus1 = self.generator.alpha_torch[t_minus1] #实际上是alpha杠
                    xt_minus1 = (alpha_t_minus1**0.5)*x0_t_epsilon + (1.0 - alpha_t_minus1)**0.5*noise
                    current_sample = xt_minus1
                else :
                    current_sample = x0_t_epsilon
                t -= self.skipping_steps
            imputed_samples[:,i] = current_sample.detach()
        return imputed_samples
    def skipping_impute_epsilon_self_condition(self,observed_data,cond_mask,side_info,n_samples,itp_info):
        B,K,L = observed_data.shape
    
        imputed_samples = torch.zeros(B,n_samples,K,L)
        x0_last = torch.randn_like(observed_data)
        for i in range(n_samples):
            current_sample = torch.randn_like(observed_data)
            #for self-conditioning
            if i == 0 :
                itp_info_every_sample = itp_info.clone()
            t = self.generator.num_steps-1
            cnt = 0 
            
            while t > 0:
                t_minus1 = max(0,t - self.skipping_steps)
                diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                predicted_epsilon = self.generator.diffmodel(diff_input,torch.tensor([t]).to(self.device),side_info,itp_info_every_sample,cond_mask)
                coeff1_t = 1/(self.generator.alpha_torch[t])**0.5
                coeff2_t = (1-self.generator.alpha_torch[t])**0.5
                x0_t_epsilon = coeff1_t*(current_sample-coeff2_t*predicted_epsilon)
                #####
                x0_last = x0_t_epsilon
                #####
                noise = torch.randn_like(current_sample)
                alpha_t_minus1 = self.generator.alpha_torch[t_minus1] #实际上是alpha杠
                xt_minus1 = (alpha_t_minus1**0.5)*x0_t_epsilon + (1.0 - alpha_t_minus1)**0.5*noise
                current_sample = xt_minus1
                t -= self.skipping_steps
                # if cnt == 10:
                #     print(cnt)
                #     itp_info_every_sample = ((1-cond_mask)*x0_t_epsilon + cond_mask*observed_data).unsqueeze(1).clone() #(B,1,K,L)
                # cnt+=1    
                #itp_info_every_sample = observed_data.unsqueeze(1)
            random_number = random.random()
            random_number = 0.05
            itp_info_every_sample = ((random_number*((1-cond_mask)*x0_last+ cond_mask*observed_data)).unsqueeze(1).clone()+(1-random_number)*itp_info.clone())
            imputed_samples[:,i] = current_sample.detach()
        return imputed_samples
    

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
    
    def skipping_impute_consistency_x0(self,observed_data,cond_mask,side_info,n_samples,itp_info):
        B,K,L = observed_data.shape
        # a = 59
        # b = 58
        # c = 58
        # d = 58
        # e = 58
        # list1 = [99,a,b,c,d,e]
        # list2 = [a,b,c,d,e,0]
        list1 = [99,2,1]
        list2 = [2,1,0]
        imputed_samples = torch.zeros(B,n_samples,K,L)

        for i in range(n_samples):
            current_sample = torch.randn_like(observed_data)

            s = 0
            while s < len(list1):
                t = list1[s]        
                t_minus1 = list2[s]
                diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                predicted_x0 = self.generator.diffmodel(diff_input,torch.tensor([t]).to(self.device),side_info,itp_info,cond_mask)
                noise = torch.randn_like(current_sample)
                alpha_t_minus1 = self.generator.alpha_torch[t_minus1] #实际上是alpha杠
                xt_minus1 = (alpha_t_minus1**0.5)*predicted_x0 + (1.0 - alpha_t_minus1)**0.5*noise
                current_sample = xt_minus1
                s += 1
            imputed_samples[:,i] = current_sample.detach()
        return imputed_samples
    def skipping_impute_consistency_epsilon_truncated(self,observed_data,cond_mask,side_info,n_samples,itp_info):
        B,K,L = observed_data.shape
        # a = 59
        # b = 58
        # c = 58
        # d = 58
        # e = 58
        # list1 = [99,a,b,c,d,e]
         # list2 = [a,b,c,d,e,0]
        truncated_points = 1
        list1 = self.list1
        list2 = list1[1:]
        list2.append(0)
        imputed_samples = torch.zeros(B,n_samples,K,L)

        for i in range(n_samples):
            if i == 0 or truncated_points==0:
                current_sample = torch.randn_like(observed_data)
            elif i == 1:
                current_sample = cache
                for j in range(truncated_points):
                    list1 = list1[1:]
                    list2 = list2[1:]
            else:
                current_sample = cache
       
            s = 0
            while s < len(list1):
                t = list1[s]        
                t_minus1 = list2[s]
                
                diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                predicted_epsilon = self.generator.diffmodel(diff_input,torch.tensor([t]).to(self.device),side_info,itp_info,cond_mask)
                coeff1_t = 1/(self.generator.alpha_torch[t])**0.5
                coeff2_t = (1-self.generator.alpha_torch[t])**0.5
                x0_t_epsilon = coeff1_t*(current_sample-coeff2_t*predicted_epsilon)

                scale = 1
                noise = torch.randn_like(current_sample)
                alpha_t_minus1 = self.generator.alpha_torch[t_minus1] #实际上是alpha杠
                xt_minus1 = (alpha_t_minus1**0.5)*x0_t_epsilon + scale*(1.0 - alpha_t_minus1)**0.5*noise
                if t_minus1==0:
                    current_sample = x0_t_epsilon
                else:
                    current_sample = xt_minus1
                if i==0 and s==truncated_points-1:
                    cache = xt_minus1

                s += 1
            imputed_samples[:,i] = current_sample.detach()
        return imputed_samples
    def skipping_impute_consistency_epsilon(self,observed_data,cond_mask,side_info,n_samples,itp_info):
        B,K,L = observed_data.shape
      
       
        list1 = self.list1
        list2 = list1[1:]
        list2.append(0)
        imputed_samples = torch.zeros(B,n_samples,K,L)

        for i in range(n_samples):
            current_sample = torch.randn_like(observed_data)

            s = 0
            while s < len(list1):
                t = list1[s]        
                t_minus1 = list2[s]
                if s>=0:
                    diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                    predicted_epsilon = self.generator.diffmodel(diff_input,torch.tensor([t]).to(self.device),side_info,itp_info,cond_mask)
                    coeff1_t = 1/(self.generator.alpha_torch[t])**0.5
                    coeff2_t = (1-self.generator.alpha_torch[t])**0.5
                    x0_t_epsilon = coeff1_t*(current_sample-coeff2_t*predicted_epsilon)

    
                    scale = 1
                    noise = torch.randn_like(current_sample)
                    alpha_t_minus1 = self.generator.alpha_torch[t_minus1] #实际上是alpha杠
                    xt_minus1 = (alpha_t_minus1**0.5)*x0_t_epsilon + scale*(1.0 - alpha_t_minus1)**0.5*noise
                    if self.noise_mode == "uniform" or t_minus1 > 10:
                        current_sample = xt_minus1
                    else:
                        current_sample = x0_t_epsilon
                        
                else:
                    x0_t_cond = itp_info.squeeze()
                    scale = 1
                    noise = torch.randn_like(current_sample)
                    alpha_t_minus1 = self.generator.alpha_torch[t_minus1] #实际上是alpha杠
                    xt_minus1 = (alpha_t_minus1**0.5)*x0_t_cond + scale*(1.0 - alpha_t_minus1)**0.5*noise
                    current_sample = xt_minus1

            
                s += 1
            imputed_samples[:,i] = current_sample.detach()
        return imputed_samples
    
    ##################################################################################
    def _to_numpy(self, x):
        if torch.is_tensor(x):
            return x.detach().cpu().float().numpy()
        return np.asarray(x, dtype=np.float32)

    def _flatten_missing_only(self, x, missing_mask):
        x = self._to_numpy(x)
        missing_mask = self._to_numpy(missing_mask).astype(bool)
        vec = x[missing_mask]
        if vec.size == 0:
            raise ValueError("missing_mask 没有有效位置，无法做 missing-only 可视化")
        return vec.reshape(-1)

    def _masked_mae_numpy(self, pred, target, mask, scaler=None):
        pred = self._to_numpy(pred)
        target = self._to_numpy(target)
        mask = self._to_numpy(mask)
        abs_err = np.abs(pred - target) * mask
        if scaler is not None:
            scaler = self._to_numpy(scaler)
            if scaler.ndim == 1:
                scaler = scaler[:, None]
            abs_err = abs_err * scaler
        denom = np.sum(mask)
        if denom <= 0:
            return 0.0
        return float(np.sum(abs_err) / denom)

    def DDIMimpute_with_trajectory(
        self,
        observed_data,
        cond_mask,
        side_info,
        n_samples,
        itp_info,
        eta,
        observed_mask=None,
    ):
        DDIM_seq1 = self.list1.copy()
        DDIM_seq2 = DDIM_seq1[1:] + [0]

        B, K, L = observed_data.shape
        imputed_samples = torch.zeros(B, n_samples, K, L, device=self.device)
        trajectories = []

        for i in range(n_samples):
            current_sample = torch.randn_like(observed_data)
            scale = [1,1,1,1,1,1,1,1,1,1,1]

            traj = {
                "x_t": [],
                "x0_t": [],
                "x_tminus1": [],
                "t_list": [],
                "tminus1_list": [],
            }

            for s in range(len(DDIM_seq1)):
                t = DDIM_seq1[s]
                t_minus1 = DDIM_seq2[s]

                traj["x_t"].append(current_sample.detach().clone())
                traj["t_list"].append(int(t))
                traj["tminus1_list"].append(int(t_minus1))

                diff_input = ((1-cond_mask)*current_sample).unsqueeze(1)
                predicted = self.generator.diffmodel(diff_input, torch.tensor(t).to(self.device), side_info, itp_info, cond_mask)
                X0_t = (current_sample - predicted*((1-self.generator.alpha_torch[t])**0.5))/(self.generator.alpha_torch[t]**0.5)
                traj["x0_t"].append(X0_t.detach().clone())

                eta_star = (1 - self.generator.alpha_torch[t_minus1])**0.5/((1-(self.generator.alpha_torch[t]/self.generator.alpha_torch[t_minus1]))*((1-self.generator.alpha_torch[t_minus1])/(1-self.generator.alpha_torch[t])))**0.5
                eta_val = eta_star*scale[s]
                c1 = eta_val * ((1-(self.generator.alpha_torch[t]/self.generator.alpha_torch[t_minus1]))*((1-self.generator.alpha_torch[t_minus1])/(1-self.generator.alpha_torch[t])))**0.5
                c2 = max(0, ((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5)
                noise = torch.randn_like(current_sample)
                x_tminus1 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted + c1*noise
                traj["x_tminus1"].append(x_tminus1.detach().clone())

                if t_minus1 > 10:
                    current_sample = x_tminus1
                else:
                    current_sample = X0_t

            imputed_samples[:, i] = current_sample.detach()
            trajectories.append(traj)

        return {
            "samples": imputed_samples,
            "trajectories": trajectories,
        }

    # def visualize_ddim_trajectory_2d_missing_only(
    #     self,
    #     observed_data,
    #     target_mask,
    #     coeffs,
    #     samples,
    #     trajectories,
    #     batch_idx=0,
    #     show_sample_ids=(0,),
    #     save_path="./pictures/ddim_traj_missing_only_pems08.pdf",
    #     title="DDIM Trajectory in 2D (Missing Only)",
    #     annotate_step=True,
    #     arrow_mutation_scale=16,
    # ):
    #     true_ts = observed_data[batch_idx]
    #     coeff_ts = coeffs[batch_idx]
    #     missing_mask = (target_mask[batch_idx] > 0).float()
    #     final_samples = samples[batch_idx]
    #     aggregate = final_samples.median(dim=0).values

    #     coeff_mae = self._masked_mae_numpy(coeff_ts, true_ts, missing_mask, scaler=self.train_std)
    #     agg_mae = self._masked_mae_numpy(aggregate, true_ts, missing_mask, scaler=self.train_std)

    #     all_vecs = []
    #     meta = []

    #     all_vecs.append(self._flatten_missing_only(true_ts, missing_mask))
    #     meta.append({"type": "true", "label": "True"})
    #     all_vecs.append(self._flatten_missing_only(coeff_ts, missing_mask))
    #     meta.append({"type": "coeffs", "label": "Coeffs"})
    #     all_vecs.append(self._flatten_missing_only(aggregate, missing_mask))
    #     meta.append({"type": "aggregate", "label": "Aggregate(median)"})

    #     for sid in range(final_samples.shape[0]):
    #         all_vecs.append(self._flatten_missing_only(final_samples[sid], missing_mask))
    #         meta.append({"type": "final_sample", "sample_id": sid, "label": f"final_{sid}"})

    #     for sid in show_sample_ids:
    #         traj = trajectories[sid]
    #         for step_idx in range(len(traj["x_t"])):
    #             all_vecs.append(self._flatten_missing_only(traj["x_t"][step_idx][batch_idx], missing_mask))
    #             meta.append({"type": "x_t", "sample_id": sid, "step_idx": step_idx, "t": traj["t_list"][step_idx]})
    #             all_vecs.append(self._flatten_missing_only(traj["x0_t"][step_idx][batch_idx], missing_mask))
    #             meta.append({"type": "x0_t", "sample_id": sid, "step_idx": step_idx, "t": traj["t_list"][step_idx]})
    #             all_vecs.append(self._flatten_missing_only(traj["x_tminus1"][step_idx][batch_idx], missing_mask))
    #             meta.append({"type": "x_tminus1", "sample_id": sid, "step_idx": step_idx, "t": traj["tminus1_list"][step_idx]})

    #     X = np.stack(all_vecs, axis=0)
    #     if X.shape[1] < 2:
    #         if X.shape[1] == 1:
    #             X = np.concatenate([X, np.zeros((X.shape[0], 1))], axis=1)
    #         else:
    #             raise ValueError("missing-only 向量维度为 0，无法做 PCA")

    #     reducer = PCA(n_components=2)
    #     Z = reducer.fit_transform(X)

    #     plt.figure(figsize=(12, 9))
    #     used_labels = set()

    #     for i, m in enumerate(meta):
    #         label = None if m.get("label") in used_labels else m.get("label")
    #         if label is not None:
    #             used_labels.add(label)
    #         if m["type"] == "true":
    #             plt.scatter(Z[i, 0], Z[i, 1], marker="*", s=280, zorder=10, label=label)
    #         elif m["type"] == "coeffs":
    #             plt.scatter(Z[i, 0], Z[i, 1], marker="s", s=170, alpha=0.95, zorder=9, label=label)
    #         elif m["type"] == "aggregate":
    #             plt.scatter(Z[i, 0], Z[i, 1], marker="D", s=220, alpha=0.95, zorder=10, label=label)
    #         elif m["type"] == "final_sample":
    #             plt.scatter(Z[i, 0], Z[i, 1], marker="^", s=95, alpha=0.70)

    #     for sid in show_sample_ids:
    #         traj_len = len(trajectories[sid]["x_t"])
    #         for step_idx in range(traj_len):
    #             idx_xt = next(i for i, m in enumerate(meta) if m["type"] == "x_t" and m["sample_id"] == sid and m["step_idx"] == step_idx)
    #             idx_x0t = next(i for i, m in enumerate(meta) if m["type"] == "x0_t" and m["sample_id"] == sid and m["step_idx"] == step_idx)
    #             idx_xtm1 = next(i for i, m in enumerate(meta) if m["type"] == "x_tminus1" and m["sample_id"] == sid and m["step_idx"] == step_idx)

    #             p_xt = Z[idx_xt]
    #             p_x0t = Z[idx_x0t]
    #             p_xtm1 = Z[idx_xtm1]

    #             plt.annotate("", xy=(p_x0t[0], p_x0t[1]), xytext=(p_xt[0], p_xt[1]),
    #                 arrowprops=dict(arrowstyle="-|>", lw=2.0, alpha=0.95, mutation_scale=arrow_mutation_scale, shrinkA=8, shrinkB=8), zorder=6)
    #             plt.annotate("", xy=(p_xtm1[0], p_xtm1[1]), xytext=(p_x0t[0], p_x0t[1]),
    #                 arrowprops=dict(arrowstyle="-|>", lw=2.0, linestyle="--", alpha=0.95, mutation_scale=arrow_mutation_scale, shrinkA=8, shrinkB=8), zorder=6)

    #             plt.scatter(p_xt[0], p_xt[1], s=52, alpha=0.92, zorder=7)
    #             plt.scatter(p_x0t[0], p_x0t[1], marker="x", s=62, alpha=0.95, zorder=8)
    #             plt.scatter(p_xtm1[0], p_xtm1[1], marker="o", s=30, alpha=0.75, zorder=7)

    #             if annotate_step:
    #                 plt.annotate(f"{step_idx}", xy=(p_xt[0], p_xt[1]), xytext=(6, 6),
    #                     textcoords="offset points", fontsize=8, alpha=0.85, ha="left", va="bottom",
    #                     bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.7, edgecolor="none"))

    #     info_text = f"Coeff MAE: {coeff_mae:.4f}\nAggregate MAE: {agg_mae:.4f}"
    #     plt.gca().text(0.02, 0.98, info_text, transform=plt.gca().transAxes, fontsize=11,
    #         verticalalignment="top", bbox=dict(boxstyle="round", facecolor="white", alpha=0.88))

    #     plt.title(title)
    #     plt.xlabel("PCA-1")
    #     plt.ylabel("PCA-2")
    #     plt.grid(alpha=0.25)
    #     plt.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, frameon=True)
    #     plt.tight_layout(rect=[0, 0.06, 1, 1])

    #     save_dir = os.path.dirname(save_path)
    #     if save_dir:
    #         os.makedirs(save_dir, exist_ok=True)
    #     plt.savefig(save_path, dpi=200, bbox_inches="tight")
    #     plt.close()
    #     return save_path
    def visualize_ddim_trajectory_2d_missing_only(
        self,
        observed_data,      # (B,K,L)
        target_mask,        # (B,K,L), 1 表示待评估/插补位置
        coeffs,             # (B,K,L)
        samples,            # (B,n_samples,K,L)
        trajectories,       # from DDIMimpute_with_trajectory
        batch_idx=0,
        show_sample_ids=(0,),
        save_path="./pictures/ddim_traj_missing_only.pdf",
        title="TurboDTI-S1 Trajectory in 2D (Missing Only)",
        annotate_step=True,         # 是否标注 step 编号
        arrow_mutation_scale=24,    # 箭头大小，已放大
        dpi=600,                    # 输出分辨率
        font_scale=2,             # 字体整体放大倍率
    ):

        # ================= 字体与图形参数 =================
        title_fs = 25
        label_fs = 25
        tick_fs = 25
        legend_fs = 25
        step_fs = 25
        info_fs = 25

        true_ts = observed_data[batch_idx]                # (K,L)
        coeff_ts = coeffs[batch_idx]                      # (K,L)
        missing_mask = (target_mask[batch_idx] > 0).float()
        final_samples = samples[batch_idx]                # (n_samples,K,L)
        aggregate = final_samples.median(dim=0).values    # (K,L)

        # MAE，按 test_step 口径乘 scaler
        coeff_mae = self._masked_mae_numpy(
            coeff_ts,
            true_ts,
            missing_mask,
            scaler=self.train_std
        )
        agg_mae = self._masked_mae_numpy(
            aggregate,
            true_ts,
            missing_mask,
            scaler=self.train_std
        )

        all_vecs = []
        meta = []

        # 静态点
        all_vecs.append(self._flatten_missing_only(true_ts, missing_mask))
        meta.append({"type": "true", "label": "True"})

        all_vecs.append(self._flatten_missing_only(coeff_ts, missing_mask))
        meta.append({"type": "coeffs", "label": "Coeffs"})

        all_vecs.append(self._flatten_missing_only(aggregate, missing_mask))
        meta.append({"type": "aggregate", "label": "Aggregate(median)"})

        for sid in range(final_samples.shape[0]):
            all_vecs.append(self._flatten_missing_only(final_samples[sid], missing_mask))
            meta.append({
                "type": "final_sample",
                "sample_id": sid,
                "label": f"final_{sid}"
            })

        # 轨迹点：x_t, x0_t, x_tminus1
        for sid in show_sample_ids:
            traj = trajectories[sid]
            for step_idx in range(len(traj["x_t"])):
                all_vecs.append(self._flatten_missing_only(traj["x_t"][step_idx][batch_idx], missing_mask))
                meta.append({
                    "type": "x_t",
                    "sample_id": sid,
                    "step_idx": step_idx,
                    "t": traj["t_list"][step_idx]
                })

                all_vecs.append(self._flatten_missing_only(traj["x0_t"][step_idx][batch_idx], missing_mask))
                meta.append({
                    "type": "x0_t",
                    "sample_id": sid,
                    "step_idx": step_idx,
                    "t": traj["t_list"][step_idx]
                })

                all_vecs.append(self._flatten_missing_only(traj["x_tminus1"][step_idx][batch_idx], missing_mask))
                meta.append({
                    "type": "x_tminus1",
                    "sample_id": sid,
                    "step_idx": step_idx,
                    "t": traj["tminus1_list"][step_idx]
                })

        X = np.stack(all_vecs, axis=0)

        if X.shape[1] < 2:
            if X.shape[1] == 1:
                X = np.concatenate([X, np.zeros((X.shape[0], 1))], axis=1)
            else:
                raise ValueError("missing-only 向量维度为 0，无法做 PCA")

        reducer = PCA(n_components=2)
        Z = reducer.fit_transform(X)

        # ================= 放大画布 =================
        plt.figure(figsize=(16, 12))
        used_labels = set()

        # 先画静态参考点
        for i, m in enumerate(meta):
            label = None if m.get("label") in used_labels else m.get("label")
            if label is not None:
                used_labels.add(label)

            if m["type"] == "true":
                plt.scatter(
                    Z[i, 0], Z[i, 1],
                    marker="*",
                    s=420,
                    zorder=10,
                    label=label
                )
            elif m["type"] == "coeffs":
                plt.scatter(
                    Z[i, 0], Z[i, 1],
                    marker="s",
                    s=250,
                    alpha=0.95,
                    zorder=9,
                    label=label
                )
            elif m["type"] == "aggregate":
                plt.scatter(
                    Z[i, 0], Z[i, 1],
                    marker="D",
                    s=320,
                    alpha=0.95,
                    zorder=10,
                    label=label
                )
            elif m["type"] == "final_sample":
                plt.scatter(
                    Z[i, 0], Z[i, 1],
                    marker="^",
                    s=130,
                    alpha=0.70
                )

        # 再按 x_t -> x0_t -> x_tminus1 的顺序画箭头
        for sid in show_sample_ids:
            traj_len = len(trajectories[sid]["x_t"])
            for step_idx in range(traj_len):
                idx_xt = next(
                    i for i, m in enumerate(meta)
                    if m["type"] == "x_t" and m["sample_id"] == sid and m["step_idx"] == step_idx
                )
                idx_x0t = next(
                    i for i, m in enumerate(meta)
                    if m["type"] == "x0_t" and m["sample_id"] == sid and m["step_idx"] == step_idx
                )
                idx_xtm1 = next(
                    i for i, m in enumerate(meta)
                    if m["type"] == "x_tminus1" and m["sample_id"] == sid and m["step_idx"] == step_idx
                )

                p_xt = Z[idx_xt]
                p_x0t = Z[idx_x0t]
                p_xtm1 = Z[idx_xtm1]

                # x_t -> x0_t：实线箭头
                plt.annotate(
                    "",
                    xy=(p_x0t[0], p_x0t[1]),
                    xytext=(p_xt[0], p_xt[1]),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        lw=2.8,
                        alpha=0.95,
                        mutation_scale=arrow_mutation_scale,
                        shrinkA=10,
                        shrinkB=10,
                    ),
                    zorder=6,
                )

                # x0_t -> x_tminus1：虚线箭头
                plt.annotate(
                    "",
                    xy=(p_xtm1[0], p_xtm1[1]),
                    xytext=(p_x0t[0], p_x0t[1]),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        lw=2.8,
                        linestyle="--",
                        alpha=0.95,
                        mutation_scale=arrow_mutation_scale,
                        shrinkA=10,
                        shrinkB=10,
                    ),
                    zorder=6,
                )

                # 点
                plt.scatter(
                    p_xt[0], p_xt[1],
                    s=80,
                    alpha=0.92,
                    zorder=7
                )  # x_t：圆点

                plt.scatter(
                    p_x0t[0], p_x0t[1],
                    marker="x",
                    s=95,
                    alpha=0.95,
                    zorder=8
                )  # x0_t：叉号

                plt.scatter(
                    p_xtm1[0], p_xtm1[1],
                    marker="o",
                    s=55,
                    alpha=0.75,
                    zorder=7
                )  # x_tminus1：小圆点

                # 可选：标 step 编号，标在 x_t 附近
                if annotate_step:
                    plt.annotate(
                        f"{step_idx}",
                        xy=(p_xt[0], p_xt[1]),
                        xytext=(8, 8),
                        textcoords="offset points",
                        fontsize=step_fs,
                        alpha=0.90,
                        ha="left",
                        va="bottom",
                        bbox=dict(
                            boxstyle="round,pad=0.20",
                            facecolor="white",
                            alpha=0.75,
                            edgecolor="none"
                        )
                    )

        # 把误差写到图上
        info_text = f"Coeff MAE: {coeff_mae:.4f}\nAggregate MAE: {agg_mae:.4f}"
        plt.gca().text(
            0.02, 0.98, info_text,
            transform=plt.gca().transAxes,
            fontsize=info_fs,
            verticalalignment="top",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                alpha=0.88
            )
        )

        # ================= 标题、坐标轴、刻度字体放大 =================
        plt.title(title, fontsize=title_fs, fontweight="bold", pad=16)
        plt.xlabel("PCA-1", fontsize=label_fs)
        plt.ylabel("PCA-2", fontsize=label_fs)

        plt.xticks(fontsize=tick_fs)
        plt.yticks(fontsize=tick_fs)

        plt.grid(alpha=0.25)

        plt.legend(
            fontsize=legend_fs,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.08),
            ncol=4,
            frameon=True
        )

        plt.tight_layout(rect=[0, 0.06, 1, 1])

        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.close()

        return save_path
    ##################################################################################

    def DDIMimpute(self, observed_data, cond_mask, side_info, n_samples,itp_info,eta,observed_mask=None):
        # speed_up =20
        # DDIM_seq1 = []
        # for i in range(self.generator.num_steps-1 ,0 , -speed_up):
        #     DDIM_seq1.append(i)  
        # DDIM_seq2 = DDIM_seq1[1:]
        # DDIM_seq2.append(0)
        # print(DDIM_seq1)
        # print(DDIM_seq2)

        # #先密集后疏松
        DDIM_seq1 = self.list1
        DDIM_seq2 = DDIM_seq1[1:]
        DDIM_seq2.append(0)
        #先疏松后密集
        #DDIM_seq1 = generate_descending_sequence(17)
        #DDIM_seq1 = [99,8]
        

        B, K, L = observed_data.shape
        #noise_a = torch.randn_like(observed_data)   
        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)


        for i in range(n_samples):     
            current_sample = torch.randn_like(observed_data)      
            #current_sample = noise_a  
            scale = [1,1,1,1,1,1,1,1,1,1,1] 
            #scale = [0,0,0,0,0,0,0,0,0,0,0,0]
            for s in range(0,len(DDIM_seq1)):
                t = DDIM_seq1[s]
                t_minus1 = DDIM_seq2[s]
                
                    
                if s == -1:
                    predicted = current_sample
                    X0_t =  (current_sample-predicted*((1-self.generator.alpha_torch[t])**0.5))/(self.generator.alpha_torch[t]**0.5)
                else:
                    diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                    
                    predicted = self.generator.diffmodel(diff_input,torch.tensor(t).to(self.device), side_info, itp_info,cond_mask)  
                    X0_t = (current_sample-predicted*((1-self.generator.alpha_torch[t])**0.5))/(self.generator.alpha_torch[t]**0.5)
                # observed_data_max = torch.max(observed_data * cond_mask, dim=-1, keepdim=True)[0]
                # observed_data_min = torch.min(observed_data * cond_mask, dim=-1, keepdim=True)[0]
                # observed_data_max = torch.max(observed_data * cond_mask)
                # observed_data_min = torch.min(observed_data * cond_mask)

                # # # 使用可见部分的最大值和最小值来裁剪current_sample
                # X0_t= torch.max(X0_t, observed_data_min)
                # X0_t = torch.min(X0_t, observed_data_max)
                ### eta 暂时取0
                # if t_minus1 > 0:
                eta_star = (1 - self.generator.alpha_torch[t_minus1])**0.5/((1-(self.generator.alpha_torch[t]/self.generator.alpha_torch[t_minus1]))*((1-self.generator.alpha_torch[t_minus1])/(1-self.generator.alpha_torch[t])))**0.5
                eta = eta_star*scale[s]
                c1 = (
                        eta * ((1-(self.generator.alpha_torch[t]/self.generator.alpha_torch[t_minus1]))*((1-self.generator.alpha_torch[t_minus1])/(1-self.generator.alpha_torch[t])))**0.5
                )
                c2 = max(0,((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5)
                noise = torch.randn_like(current_sample)
                x_tminus1 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted + c1*noise
                #c2 = (1 - self.generator.alpha_torch[t_minus1])**0.5
                # x_tminus1_eta0 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t  + c2*predicted
                # eval_mask = observed_mask-cond_mask
                # print(f"第{t_minus1}步随机误差:",((x_tminus1-observed_data)**2*eval_mask).sum()/eval_mask.sum())
                # print(f"第{t_minus1}步确定误差:",((x_tminus1_eta0-observed_data)**2*eval_mask).sum()/eval_mask.sum())
                #really important
                #current_sample = x_tminus1
                if t_minus1 > 10:
                    current_sample = x_tminus1
                # else:
                #     c2 = ((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5
                #     current_sample = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted
                else :
                    current_sample = X0_t
            imputed_samples[:, i] = current_sample.detach()
        return imputed_samples
    
    def DDIMimpute_randomness(self, observed_data, cond_mask, side_info, n_samples,itp_info,eta,observed_mask=None,randomness_list=None):


        # #先密集后疏松
        DDIM_seq1 = self.list1
        DDIM_seq2 = DDIM_seq1[1:]
        DDIM_seq2.append(0)
        #先疏松后密集
        #DDIM_seq1 = generate_descending_sequence(17)
        #DDIM_seq1 = [99,8]
        

        B, K, L = observed_data.shape
        #noise_a = torch.randn_like(observed_data)   
        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)


        for i in range(n_samples):     
            current_sample = torch.randn_like(observed_data)      
            #current_sample = noise_a  
            scale = self.randomness_list
            for s in range(0,len(DDIM_seq1)):
                t = DDIM_seq1[s]
                t_minus1 = DDIM_seq2[s]
                
                    
                if s == -1:
                    predicted = current_sample
                    X0_t =  (current_sample-predicted*((1-self.generator.alpha_torch[t])**0.5))/(self.generator.alpha_torch[t]**0.5)
                else:
                    diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                    
                    predicted = self.generator.diffmodel(diff_input,torch.tensor(t).to(self.device), side_info, itp_info,cond_mask)  
                    X0_t = (current_sample-predicted*((1-self.generator.alpha_torch[t])**0.5))/(self.generator.alpha_torch[t]**0.5)
                ### eta 暂时取0
                # if t_minus1 > 0:
                eta_star = (1 - self.generator.alpha_torch[t_minus1])**0.5/((1-(self.generator.alpha_torch[t]/self.generator.alpha_torch[t_minus1]))*((1-self.generator.alpha_torch[t_minus1])/(1-self.generator.alpha_torch[t])))**0.5
                eta = eta_star*scale[s]
                c1 = (
                        eta * ((1-(self.generator.alpha_torch[t]/self.generator.alpha_torch[t_minus1]))*((1-self.generator.alpha_torch[t_minus1])/(1-self.generator.alpha_torch[t])))**0.5
                )
                c2 = max(0,((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5)
                noise = torch.randn_like(current_sample)
                x_tminus1 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted + c1*noise
                #c2 = (1 - self.generator.alpha_torch[t_minus1])**0.5
                # x_tminus1_eta0 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t  + c2*predicted
                # eval_mask = observed_mask-cond_mask
                # print(f"第{t_minus1}步随机误差:",((x_tminus1-observed_data)**2*eval_mask).sum()/eval_mask.sum())
                # print(f"第{t_minus1}步确定误差:",((x_tminus1_eta0-observed_data)**2*eval_mask).sum()/eval_mask.sum())
                #really important
                #current_sample = x_tminus1
                if t_minus1 > 10:
                    current_sample = x_tminus1
                # else:
                #     c2 = ((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5
                #     current_sample = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted
                else :
                    current_sample = X0_t
            imputed_samples[:, i] = current_sample.detach()
        return imputed_samples
    
    
    def test_for_x0_consistency(self,t,t_minus1,diff_input_t,diff_input_tminus1,observed_data,side_info,itp_info,cond_mask,observed_mask):
        scaler = torch.from_numpy(self.train_std).to(self.device).float()
        eval_mask = observed_mask-cond_mask
        num_eval = eval_mask.sum()
        x0_t = self.generator.diffmodel(diff_input_t,torch.tensor([t]).to(self.device),side_info,itp_info,cond_mask)
        x0_tminus1 = self.generator.diffmodel(diff_input_tminus1,torch.tensor([t_minus1]).to(self.device),side_info,itp_info,cond_mask)

        # consistency_loss = (x0_t-x0_tminus1)**2*eval_mask*(scaler**2)
        # x0_t_loss = (x0_t-observed_data)**2*eval_mask*(scaler**2)
        # x0_tminus1_loss = (x0_tminus1-observed_data)**2*eval_mask*(scaler**2)

        # consistency_loss = torch.abs(x0_t-x0_tminus1)*eval_mask*(scaler)
        # x0_t_loss = torch.abs(x0_t-observed_data)*eval_mask*(scaler)
        # x0_tminus1_loss = torch.abs(x0_tminus1-observed_data)*eval_mask*(scaler)
        consistency_loss = (x0_t-x0_tminus1)**2*eval_mask
        x0_t_loss = (x0_t-observed_data)**2*eval_mask
        x0_tminus1_loss = (x0_tminus1-observed_data)**2*eval_mask

        print("一致性差异：",consistency_loss.sum()/(num_eval if num_eval>0 else 1))
        print("x0t误差",x0_t_loss.sum()/(num_eval if num_eval>0 else 1))
        print("x0t-1误差",x0_tminus1_loss.sum()/(num_eval if num_eval>0 else 1))
        return 0
    
    def test_for_epsilon_consistency(self,t,t_minus1,diff_input_t,diff_input_tminus1,observed_data,side_info,itp_info,cond_mask,observed_mask,x_t,x_tminus1):
        scaler = torch.from_numpy(self.train_std).to(self.device).float()
        eval_mask = observed_mask-cond_mask
        num_eval = eval_mask.sum()
        epsilon0_t = self.generator.diffmodel(diff_input_t,torch.tensor([t]).to(self.device),side_info,itp_info,cond_mask)
        epsilon0_tminus1 = self.generator.diffmodel(diff_input_tminus1,torch.tensor([t_minus1]).to(self.device),side_info,itp_info,cond_mask)

        coeff1_t = 1/(self.generator.alpha_torch[t])**0.5
        coeff2_t = (1-self.generator.alpha_torch[t])**0.5
        x0_t = coeff1_t*(x_t-coeff2_t*epsilon0_t)

        coeff1_tminus1 = 1/(self.generator.alpha_torch[t_minus1])**0.5
        coeff2_tminus1 = (1-self.generator.alpha_torch[t_minus1])**0.5
        x0_tminus1 = coeff1_tminus1*(x_tminus1-coeff2_tminus1*epsilon0_tminus1)

        consistency_loss = (x0_t-x0_tminus1)**2*eval_mask
        x0_t_loss = (x0_t-observed_data)**2*eval_mask
        x0_tminus1_loss = (x0_tminus1-observed_data)**2*eval_mask

        # consistency_loss = (x0_t-x0_tminus1)**2*eval_mask*(scaler**2)
        # x0_t_loss = (x0_t-observed_data)**2*eval_mask*(scaler**2)
        # x0_tminus1_loss = (x0_tminus1-observed_data)**2*eval_mask*(scaler**2)

        # consistency_loss = torch.abs(x0_t-x0_tminus1)*eval_mask*(scaler)
        # x0_t_loss = torch.abs(x0_t-observed_data)*eval_mask*(scaler)
        # x0_tminus1_loss = torch.abs(x0_tminus1-observed_data)*eval_mask*(scaler)
        print("一致性差异：",consistency_loss.sum()/(num_eval if num_eval>0 else 1))
        print("x0t误差",x0_t_loss.sum()/(num_eval if num_eval>0 else 1))
        print("x0t-1误差",x0_tminus1_loss.sum()/(num_eval if num_eval>0 else 1))
        return 0
    
    def showcoeff(self):
        for t in range(0,50):
            # sigma = (
            #                 (1.0 - self.generator.alpha[t - 1]) / (1.0 - self.generator.alpha[t]) * self.generator.beta[t]
            #             ) ** 0.5
            # coeff = (self.generator.beta[t]**2)/(2*sigma**2*self.generator.alpha_hat[t]*(1-self.generator.alpha_torch[t]))
            coeff1 = self.generator.alpha_torch[t]
            coeff2 = (1-self.generator.alpha_torch[t])**0.5
            # coeff1 = 1/self.generator.alpha_torch[t]**0.5
            # coeff2 = (1-self.generator.alpha_torch[t])**0.5/self.generator.alpha_torch[t]**0.5
            print(f"{t}:{coeff1},{coeff2}")
            SNR = coeff1**2/coeff2**2
            print(f"the signal-to-noise ratio of {t}:{SNR}")

    def impute(self, observed_data, cond_mask, side_info, n_samples, itp_info):
        B, K, L = observed_data.shape

        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)

        for i in range(n_samples):
            

            current_sample = torch.randn_like(observed_data)

            for t in range(self.generator.num_steps - 1, -1, -1):
                
                diff_input = ((1 - cond_mask) * current_sample).unsqueeze(1)  # (B,1,K,L)
                predicted = self.generator.diffmodel(diff_input,torch.tensor([t]).to(self.device), side_info,  itp_info, cond_mask)

                coeff1 = 1 / self.generator.alpha_hat[t] ** 0.5
                coeff2 = (1 - self.generator.alpha_hat[t]) / (1 - self.generator.alpha[t]) ** 0.5
                current_sample = coeff1 * (current_sample - coeff2 * predicted)

                if t > 0:
                    noise = torch.randn_like(current_sample)
                    sigma = (
                        (1.0 - self.generator.alpha[t - 1]) / (1.0 - self.generator.alpha[t]) * self.generator.beta[t]
                    ) ** 0.5
                    current_sample += sigma * noise

            imputed_samples[:, i] = current_sample.detach()
        return imputed_samples
    


    
    # # 定义二阶 Heun's 方法
    # def heun_second_order(self, x_t, t, cond_mask, side_info, itp_info):
    #     delta_t = -1  # 时间步长

    #     # 定义ODE右侧函数 f，基于 ν 表达式
    #     def f(x, t):
    #         diff_input = ((1 - cond_mask) * x).unsqueeze(1)  # (B,1,K,L)
    #         epsilon_t = self.generator.diffmodel(diff_input,torch.tensor([t]).to(self.device), side_info,  itp_info, cond_mask)
    #         return epsilon_t

    #     def nu(x, e_t, t, t_minus1):
    #         alpha_t = self.generator.alpha_torch[t]
    #         alpha_t_minus1 = self.generator.alpha_torch[t_minus1]
    #         res = (alpha_t_minus1**0.5 / alpha_t**0.5) * x - ((alpha_t_minus1 - alpha_t) / 
    #                 (alpha_t**0.5 * (((1 - alpha_t_minus1) * alpha_t)**0.5 + ((1 - alpha_t) * alpha_t_minus1)**0.5))) * e_t
    #         return res

    #     et_1 = f(x_t, t)
    #     xt_1 = nu(x_t, et_1, t, int(t + delta_t))
    #     et_2 = f(xt_1, int(t + delta_t))

    #     et_true = 0.5 * (et_1 + et_2)  # 二阶 Heun's 方法的平均值
    #     x_prev = nu(x_t, et_true, t, int(t + delta_t))

    #     return x_prev, et_true

    # # 二阶线性多步方法
    # def linear_multistep_second_order(self, x_t, t, cond_mask, side_info, itp_info, gradients):
    #     delta_t = -1

    #     def f(x, t):
    #         diff_input = ((1 - cond_mask) * x).unsqueeze(1)  # (B,1,K,L)
    #         epsilon_t = self.generator.diffmodel(diff_input,torch.tensor([t]).to(self.device), side_info,  itp_info, cond_mask)
    #         return epsilon_t

    #     def nu(x, e_t, t, t_minus1):
    #         alpha_t = self.generator.alpha_torch[t]
    #         alpha_t_minus1 = self.generator.alpha_torch[t_minus1]
    #         res = (alpha_t_minus1**0.5 / alpha_t**0.5) * x - ((alpha_t_minus1 - alpha_t) /
    #                 (alpha_t**0.5 * (((1 - alpha_t_minus1) * alpha_t)**0.5 + ((1 - alpha_t) * alpha_t_minus1)**0.5))) * e_t
    #         return res

    #     if len(gradients) >= 1:
    #         e_t = f(x_t, t)
    #         e_t_true = (1.0 / 2.0) * (3 * e_t - gradients[-1])
    #         x_prev = nu(x_t, e_t_true, t, int(t + delta_t))
    #     else:
    #         print("Error! No enough gradients for PLMS2")

    #     gradients.append(e_t_true)
    #     if len(gradients) > 1:
    #         gradients.pop(0)
    #     return x_prev

    # # 主采样函数更新
    # def FastSTI_Sampling_order2(self, observed_data, cond_mask, side_info, n_samples, itp_info):
    #     T = 50
    #     B, K, L = observed_data.shape
    #     imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)

    #     for i in range(n_samples):
    #         t = T - 1
    #         x_T = torch.randn_like(observed_data)
    #         x_t = x_T
    #         gradients = []

    #         while t > 0:
    #             if t > T -1 -1:
    #                 x_t, e_t = self.heun_second_order(x_t, t, cond_mask, side_info, itp_info)
    #                 gradients.append(e_t)
    #                 t = t - 1
    #             else:
    #                 x_t = self.linear_multistep_second_order(x_t, t, cond_mask, side_info, itp_info, gradients)
    #                 t = t - 1

    #         imputed_samples[:, i] = x_t.detach()

    #     return imputed_samples


   # 定义二阶 Heun's 方法
    def heun_second_order(self, x_t, t, delta_t, cond_mask, side_info, itp_info):
        

        # 定义ODE右侧函数 f，基于 ν 表达式
        def f(x, t):
            diff_input = ((1 - cond_mask) * x).unsqueeze(1)  # (B,1,K,L)
            epsilon_t = self.generator.diffmodel(diff_input,torch.tensor([t]).to(self.device), side_info,  itp_info, cond_mask)
            return epsilon_t

        def nu(x, e_t, t, t_minus1):
            alpha_t = self.generator.alpha_torch[t]
            alpha_t_minus1 = self.generator.alpha_torch[t_minus1]
            res = (alpha_t_minus1**0.5 / alpha_t**0.5) * x - ((alpha_t_minus1 - alpha_t) / 
                    (alpha_t**0.5 * (((1 - alpha_t_minus1) * alpha_t)**0.5 + ((1 - alpha_t) * alpha_t_minus1)**0.5))) * e_t
            return res

        et_1 = f(x_t, t)
        xt_1 = nu(x_t, et_1, t, int(t + delta_t))
        et_2 = f(xt_1, int(t + delta_t))

        et_true = 0.5 * (et_1 + et_2)  # 二阶 Heun's 方法的平均值
        x_prev = nu(x_t, et_true, t, int(t + delta_t))

        return x_prev, et_true

    # 二阶线性多步方法
    def linear_multistep_second_order(self, x_t, t, delta_t, cond_mask, side_info, itp_info, gradients):
        delta_t = -1

        def f(x, t):
            diff_input = ((1 - cond_mask) * x).unsqueeze(1)  # (B,1,K,L)
            epsilon_t = self.generator.diffmodel(diff_input,torch.tensor([t]).to(self.device), side_info,  itp_info, cond_mask)
            return epsilon_t

        def nu(x, e_t, t, t_minus1):
            alpha_t = self.generator.alpha_torch[t]
            alpha_t_minus1 = self.generator.alpha_torch[t_minus1]
            res = (alpha_t_minus1**0.5 / alpha_t**0.5) * x - ((alpha_t_minus1 - alpha_t) /
                    (alpha_t**0.5 * (((1 - alpha_t_minus1) * alpha_t)**0.5 + ((1 - alpha_t) * alpha_t_minus1)**0.5))) * e_t
            return res

        if len(gradients) >= 1:
            e_t = f(x_t, t)
            e_t_true = (1.0 / 2.0) * (3 * e_t - gradients[-1])
            x_prev = nu(x_t, e_t_true, t, int(t + delta_t))
        else:
            print("Error! No enough gradients for PLMS2")

        gradients.append(e_t_true)
        if len(gradients) > 1:
            gradients.pop(0)
        return x_prev

    # 主采样函数更新
    def FastSTI_Sampling_order2(self, observed_data, cond_mask, side_info, n_samples, itp_info):
        T = 50
    
        B, K, L = observed_data.shape
        #delta_t_list = [-1,-16,-10,-9,-11,-2]
        #delta_t_list = [-7,-14,-6,-3,-17,-2]
        #delta_t_list = [-24,-25]
        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)

        for i in range(n_samples):
            t = T - 1
            x_T = torch.randn_like(observed_data)
            x_t = x_T
            gradients = []  
            cnt = 0

            while t > 0 and cnt<6:
                #print(t)
                delta_t = -1
                #delta_t = delta_t_list[cnt]
                if cnt == 0:
                    
                    x_t, e_t = self.heun_second_order(x_t, t,delta_t, cond_mask, side_info, itp_info)
                    gradients.append(e_t)
                    t = t + delta_t
                else:
                    
                    x_t = self.linear_multistep_second_order(x_t, t,delta_t, cond_mask, side_info, itp_info, gradients)
                    t = t + delta_t
                cnt += 1

            imputed_samples[:, i] = x_t.detach()

        return imputed_samples
    
    def compute_alpha_t(self,t):
        t_low_idx = torch.floor(torch.tensor(t)).long()
        t_high_idx = torch.ceil(torch.tensor(t)).long()
        alpha_t_low = self.generator.alpha_torch[t_low_idx]
        alpha_t_high = self.generator.alpha_torch[t_high_idx]
        alpha_t = alpha_t_low + (alpha_t_high-alpha_t_low)*(t-t_low_idx)
        # print("step",t,alpha_t)
        return alpha_t

    # 定义四阶 Runge-Kutta 方法
    def runge_kutta_fourth_order(self, x_t, t,delta_t, cond_mask, side_info, itp_info):


        
        # 定义ODE右侧函数 f，基于 ν 表达式
        def f(x, t):
            diff_input = ((1 - cond_mask) * x).unsqueeze(1)  # (B,1,K,L)
            epsilon_t = self.generator.diffmodel(diff_input,torch.tensor([t]).to(self.device), side_info,  itp_info, cond_mask)
            return epsilon_t
            
         
        def nu(x,e_t,t,t_minus1):
            alpha_t = self.compute_alpha_t(t)
            alpha_t_minus1 = self.compute_alpha_t(t_minus1)  
            epsilon = 1e-8
            res = (alpha_t_minus1**0.5/alpha_t**0.5)*x_t-((alpha_t_minus1-alpha_t)/(alpha_t**0.5*(((1-alpha_t_minus1)*alpha_t)**0.5+((1-alpha_t)*alpha_t_minus1)**0.5 )+epsilon))*e_t
            print(res)
            return res  

        et_1 = f(x_t, t)
        xt_1 = nu(x_t, et_1, t, t + delta_t / 2)
        et_2 = f(xt_1, t + delta_t / 2)
        xt_2 = nu(x_t, et_2, t, t + delta_t / 2)
        et_3 = f(xt_2, t + delta_t / 2)
        xt_3 = nu(x_t, et_3, t, t + delta_t)
        et_4 = f(xt_3, t + delta_t)



        et_true = (1.0 / 6.0) * (et_1 + 2 * et_2 + 2 * et_3 + et_4)
        x_prev = nu(x_t,et_true,t,t+delta_t)
    
        return x_prev,et_true

    # 定义四阶线性多步方法
    def linear_multistep_fourth_order(self, x_t, t, delta_t, cond_mask, side_info, itp_info, gradients):


        # 定义ODE右侧函数 f，基于 ν 表达式
        def f(x, t):
            diff_input = ((1 - cond_mask) * x).unsqueeze(1)  # (B,1,K,L)
            epsilon_t = self.generator.diffmodel(diff_input,torch.tensor([t]).to(self.device), side_info,  itp_info, cond_mask)
            return epsilon_t
            
         
        def nu(x,e_t,t,t_minus1):
            alpha_t = self.compute_alpha_t(t)
            alpha_t_minus1 = self.compute_alpha_t(t_minus1)   
            epsilon = 1e-8
            res = (alpha_t_minus1**0.5/alpha_t**0.5)*x_t-((alpha_t_minus1-alpha_t)/(alpha_t**0.5*(((1-alpha_t_minus1)*alpha_t)**0.5+((1-alpha_t)*alpha_t_minus1)**0.5 )+epsilon))*e_t
            return res  
        
        # 使用之前的梯度信息
        if len(gradients) >= 3:
            e_t = f(x_t,t)
            e_t_true = (1.0/24.0)*(55 * e_t - 59 * gradients[-1] + 37 * gradients[-2] - 9 * gradients[-3])
            x_prev = nu(x_t,e_t_true,t,t+delta_t)
        else:
            # # 梯度不足时使用简单的 Euler 方法
            # x_prev = x_t + delta_t * f_t
            print("Error! No enough gradients for PLMS4")

        # 更新梯度列表，仅保留最近的3个梯度
        gradients.append(e_t_true)
        if len(gradients) > 3:
            gradients.pop(0)
        return x_prev

    #主采样函数
    def FastSTI_Sampling_order4(self, observed_data, cond_mask, side_info, n_samples, itp_info):
        T = 50 # 总采样步数
        B, K, L = observed_data.shape
        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)
        delta_t = -1
        for i in range(n_samples):
            t = T-1
            x_T = torch.randn_like(observed_data)  # 初始高斯噪声
            x_t = x_T
            gradients = []  # 缓存梯度

            cnt = 0
            #while t > 0 and cnt<12:
            while t > 0 : 
                # 使用四阶 Runge-Kutta 方法初始化前3步
                if cnt<3:
                    x_t,e_t = self.runge_kutta_fourth_order(x_t,t,delta_t, cond_mask, side_info, itp_info)
                    gradients.append(e_t)
                    t = t+delta_t
                else:
                    # 从第四步开始，使用四阶线性多步法
                    x_t = self.linear_multistep_fourth_order(x_t, t,delta_t, cond_mask, side_info, itp_info, gradients)
                    t = t+delta_t
                cnt+=1
            # 存储每个样本的结果
            imputed_samples[:, i] = x_t.detach()

        return imputed_samples
    
    def dpm_solver(self, observed_data, cond_mask, side_info, n_samples, itp_info):
       ### for dpm solver 
        betas = torch.from_numpy(self.generator.beta)
        self.noise_schedule = NoiseScheduleVP(schedule='discrete',betas=betas)
        #self.generator.diffmodel()
       
        model_kwargs = {
            'cond_mask': cond_mask,
            'side_info': side_info,
            'itp_x': itp_info
        }

        self.model_fn = model_wrapper(
            self.generator.diffmodel,
            self.noise_schedule,
            model_type="noise",
            #model_type="x_start",
            #model_type="v",
            #model_type="score",
            model_kwargs=model_kwargs,  # 传递字典作为 model_kwargs
        )
        # 初始化DPM-Solver并采样  
        self.solver = DPM_Solver(self.model_fn, self.noise_schedule, algorithm_type="dpmsolver++")  
        B, K, L = observed_data.shape
        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)
        for i in range(n_samples):
            x_T = torch.randn_like(observed_data)
            x_sample = self.solver.sample(  
                x_T,  
                steps=4,  
                order=2,  
                #skip_type="logSNR",  
                skip_type="time_uniform",  
                #skip_type="time_quadratic", 
                method="multistep",  
                #method="singlestep_fixed",  
            )
            imputed_samples[:, i] = x_sample.detach()
        return imputed_samples
        ### end for 