####################################
from faststi_reference_sampler import (
    FastSTIReferenceSampler,
    FastSTIConfig,
    patch_continuous_diffusion_embedding,
)
########################################
n_samples = 10
list1 = [99, 85, 81, 41, 40, 25, 10]
########
# import ot 
########
import os
from sklearn.decomposition import PCA
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
import pytorch_lightning as pl
from main_model_UfoPri import PriSTI_aqi36
from main_model_itp import PriSTI_aqi36
import torch
import torch.nn.functional as F
import torch.nn as nn
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import random
from robust_estimate import *
import time
from dpm_solver_pytorch import NoiseScheduleVP,model_wrapper,DPM_Solver
from  utils import gen_mask
import torchcde

#from thop import profile  # 确保已安装 thop: pip install thop

def _to_numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)


def _flatten_missing_only(x, missing_mask):
    """
    x: (K, L)
    missing_mask: (K, L), 1 表示缺失位置
    return: (num_missing,)
    """
    x = _to_numpy(x)
    missing_mask = _to_numpy(missing_mask).astype(bool)

    vec = x[missing_mask]
    if vec.size == 0:
        raise ValueError("missing_mask 没有缺失位置，无法做 missing-only 可视化")
    return vec.reshape(-1)
class UfoPriLightningModule(pl.LightningModule):
    def __init__(self,config,device,target_dim=36,seq_len=36,teacher_ckpt="/home/duanlei/121/AccPriSTI/save/aqi36/model.pth"):
        super().__init__()
        path = "/home/duanlei/121/AccPriSTI/data/pm25/pm25_meanstd.pk"
        with open(path, "rb") as f:
            self.train_mean, self.train_std = pickle.load(f)
        self.MAE = 0
        self.MSE = 0
        
        self.list2 = [99]
        self.generator = PriSTI_aqi36(config,device,target_dim,seq_len)
        self.discriminator = PriSTI_aqi36(config,device,target_dim,seq_len)
        self.generator.load_state_dict(torch.load(teacher_ckpt))
        self.discriminator.load_state_dict(torch.load(teacher_ckpt))
        self.factor_KL = 1.0
        self.automatic_optimization = False
        self.step_counter = 0 
        self.batch_counter = 0
        self.skipping_steps = 10
        
        self.n_samples = 10
        self.noise_mode = "snr"
        self.list1 = [99]
        ######################################
        cfg = FastSTIConfig(
            train_steps=100,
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
            _,
            coeffs,
            cond_mask,
            _,
        ) = self.generator.process_data(batch)
        #path = f"/home/duanlei/AccPriSTI/sample_saved_aqiDDPM/sample_{self.step_counter}.pt"
        path = f"/home/duanlei/121/AccPriSTI/sample_easyKD/sample_{self.step_counter}.pt"
        side_info = self.generator.get_side_info(observed_tp, cond_mask)
        itp_info = coeffs.unsqueeze(1)
        if self.step_counter < 329*10:
            pass
        else:
            with torch.no_grad():  # 禁用梯度计算
            
                #samples = self.DDIMimpute(observed_data, cond_mask,  side_info, self.n_samples, itp_info,consis_flag=1,phased_flag=1,observed_mask=observed_mask) #(B,n,K,L)
                samples = self.impute(observed_data,cond_mask,side_info,1,itp_info)
                teacher_sample = samples.median(dim=1).values
            
            data = {}

            # 将数据转换为torch.Tensor类型
            data['observed_data'] = torch.tensor(observed_data, dtype=torch.float32)  # 确保使用合适的dtype
            data['cond_mask'] = torch.tensor(cond_mask, dtype=torch.float32)  # 如果是掩码，使用bool类型可能更合适
            data['observed_tp'] = torch.tensor(observed_tp, dtype=torch.float32)
            data['observed_mask'] = torch.tensor(observed_mask, dtype=torch.float32)
            data['coeffs'] = torch.tensor(coeffs, dtype=torch.float32)
            data['teacher_sample'] = torch.tensor(teacher_sample, dtype=torch.float32)

            # 保存数据
            if self.step_counter < 329*13:
                torch.save(data, path)

        self.step_counter += 1
    #################################################################
    # for sample pooling etc.
    # def training_step(self, batch, batch_idx):
    #     (
    #         observed_data,
    #         observed_mask,
    #         observed_tp,
    #         gt_mask,
    #         for_pattern_mask,
    #         _,
    #         coeffs,
    #         cond_mask,
    #         _,
    #     ) = self.generator.process_data(batch)
    #     #path = f"/home/duanlei/AccPriSTI/sample_saved_aqiDDPM/sample_{self.step_counter}.pt"
        
    #     side_info = self.generator.get_side_info(observed_tp, cond_mask)
    #     itp_info = coeffs.unsqueeze(1)
    #     with torch.no_grad():  # 禁用梯度计算
        
    #         #samples = self.DDIMimpute(observed_data, cond_mask,  side_info, self.n_samples, itp_info,consis_flag=1,phased_flag=1,observed_mask=observed_mask) #(B,n,K,L)
    #         sample_pool = self.impute(observed_data,cond_mask,side_info,500,itp_info)
            
    #     num_repeat = 31  
    #     for i in range(num_repeat):
    #         print(i)
    #         data = {}
    #         selected_idx = torch.randperm(200)[:100]  # (100,)
    #         selected_samples = sample_pool[:, selected_idx, :, :]  # shape: (B, 100, K, L)
    #         teacher_sample = selected_samples.median(dim=1).values  # shape: (B, K, L)
    #         # 将数据转换为torch.Tensor类型
    #         data['observed_data'] = torch.tensor(observed_data, dtype=torch.float32)  # 确保使用合适的dtype
    #         data['cond_mask'] = torch.tensor(cond_mask, dtype=torch.float32)  # 如果是掩码，使用bool类型可能更合适
    #         data['observed_tp'] = torch.tensor(observed_tp, dtype=torch.float32)
    #         data['observed_mask'] = torch.tensor(observed_mask, dtype=torch.float32)
    #         data['coeffs'] = torch.tensor(coeffs, dtype=torch.float32)
    #         data['teacher_sample'] = torch.tensor(teacher_sample, dtype=torch.float32)

    #         path = f"/home/duanlei/AccPriSTI/sample_aqi_hybrid/sample_{self.batch_counter+i*329}.pt"
    #         # 保存数据
    #         if self.step_counter < 10500 :
    #             torch.save(data, path)

    #         self.step_counter += 1

    #     self.batch_counter += 1
    
        

             
    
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
        self.cnt = 0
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
            rank_of_cond_mask
        ) = self.generator.process_data(batch)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()  # 确保 GPU 状态同步
        with torch.no_grad():
           
            cond_mask = gt_mask
           
            target_mask = observed_mask - cond_mask
            side_info = self.generator.get_side_info(observed_tp, cond_mask)
            itp_info = coeffs.unsqueeze(1)
            for i in range(1):
                #a = self.test_float(observed_data, cond_mask, side_info, self.n_samples, itp_info,consis_flag=1,phased_flag=1,observed_mask=observed_mask)
                #samples = self.one_step_impute_epsilon(observed_data, cond_mask, side_info, self.n_samples, itp_info)
                #samples = self.skipping_impute_consistency_epsilon(observed_data, cond_mask, side_info, self.n_samples, itp_info)

               
                start_event.record()
                #################################################
                # current_sample = torch.randn_like(observed_data)
                # diff_input = ((1 - cond_mask) * current_sample).unsqueeze(1)  # (B,1,K,L)
                # t = torch.tensor([1], dtype=torch.long).to(self.device)
                # predicted = self.generator.diffmodel(diff_input,torch.tensor([t]).to(self.device), side_info,  itp_info, cond_mask)
                # samples = predicted.unsqueeze(1)
                #################################################
                #samples = self.impute(observed_data, cond_mask, side_info, self.n_samples, itp_info)
                #samples = self.DDIMimpute(observed_data, cond_mask,  side_info, self.n_samples, itp_info,consis_flag=1,phased_flag=1,observed_mask=observed_mask)
                #samples = self.GuidedDDIMimpute(observed_data, cond_mask,  side_info, self.n_samples, itp_info,consis_flag=1,phased_flag=1,observed_mask=observed_mask)
                #samples =  self.dpm_solver(observed_data, cond_mask, side_info, self.n_samples, itp_info)
                # FastSTI-4 accelerated
                # samples = self.sampler.sample_order4(
                #     observed_data=observed_data,
                #     cond_mask=cond_mask.float(),
                #     side_info=side_info,
                #     n_samples=self.n_samples,
                #     itp_info=itp_info,
                #     accelerated=True,
                # )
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
                    observed_data,
                    cond_mask,
                    side_info,
                    self.n_samples,
                    itp_info,
                    consis_flag=1,
                    phased_flag=1,
                    observed_mask=observed_mask,
                )
                samples = out["samples"]              # (B,n_samples,K,L)
                trajectories = out["trajectories"]
                #############################################

                # 你原本 test 逻辑里会 permute 成 (B, n_samples, L, K)
                samples_eval = samples.permute(0, 1, 3, 2).to(self.device)
                samples_median = samples_eval.median(dim=1).values  # (B,L,K)

            
                end_event.record()
        
                
                if self.batch_count<5:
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
            
                self.batch_count += 1    
                #####################################################

                #samples = self.DDIMimpute_list(observed_data, cond_mask,  side_info, self.n_samples, itp_info,consis_flag=1,phased_flag=1,observed_mask=observed_mask)
                # random_tensor = torch.full(size=(observed_data.shape[0],), fill_value=0.5).to(self.device)
                # current_mask = gen_mask(cond_mask.clone(),rank_of_cond_mask,random_tensor)
                # res1 = samples.median(dim=1).values
                # observed_data_current = res1*(current_mask-cond_mask) + observed_data*cond_mask
                # current_side_info = self.generator.get_side_info(observed_tp, current_mask)
                # current_coeffs = self.compute_coeffs(observed_data_current,current_mask)
                # samples = self.DDIMimpute(observed_data_current,current_mask,current_side_info,self.n_samples,current_coeffs.unsqueeze(1),consis_flag=1,phased_flag=1,observed_mask=observed_mask)

                # side_info = self.generator.get_side_info(observed_tp,current_mask)
                # itp_info = (samples_median.values*current_mask + (1-current_mask)*coeffs).unsqueeze(1)
                # samples = self.DDIMimpute(samples_median.values*current_mask + observed_data*(1-current_mask),current_mask,side_info,self.n_samples, itp_info,consis_flag=1,phased_flag=1,observed_mask=observed_mask)

                # plain_noise,golden_noise = self.golden_noise_maker(observed_data, cond_mask, side_info,itp_info)
                # samples_golden = self.DDIMimpute_with_golden_noise(observed_data, cond_mask, side_info, self.n_samples, itp_info,consis_flag=1,phased_flag=1,start_noise=golden_noise,observed_mask=observed_mask)
                # samples_plain = self.DDIMimpute_with_golden_noise(observed_data, cond_mask, side_info, self.n_samples, itp_info,consis_flag=1,phased_flag=1,start_noise=plain_noise,observed_mask=observed_mask)
                # samples = self.DDIMimpute_Heun(observed_data, cond_mask, side_info, self.n_samples, itp_info,consis_flag=1,phased_flag=1,observed_mask=observed_mask)
                # samples =  self.dpm_solver(observed_data, cond_mask, side_info, self.n_samples, itp_info)
                #samples = self.FastSTI_Sampling_order2(observed_data, cond_mask, side_info, self.n_samples, itp_info)
                #samples = self.FastSTI_Sampling_order4(observed_data, cond_mask, side_info, self.n_samples, itp_info)
                #samples = self.impute_skip(observed_data, cond_mask, side_info, self.n_samples, itp_info)
                #samples = self.skipping_impute_consistency_x0(observed_data, cond_mask, side_info, self.n_samples, itp_info)
                #samples = self.skipping_impute_epsilon_self_condition(observed_data, cond_mask, side_info, self.n_samples, itp_info)   
                #samples = self.skipping_impute_epsilon(observed_data, cond_mask, side_info, self.n_samples, itp_info)  
                #samples = self.skipping_impute_consistency_epsilon(observed_data, cond_mask, side_info, self.n_samples, itp_info)  
                

                
                for i in range(len(cut_length)):  # to avoid double evaluation
                    target_mask[i, ..., 0 : cut_length[i].item()] = 0
                #######################################
                # 可视化（已注释）
                if batch_idx < 6:   # 只画前几个 batch，避免太慢
                    print("$$$$$$$$$$$$$$$$$$$$$$$")
                    self.visualize_ddim_trajectory_2d_missing_only(
                        observed_data=observed_data,      # (B,K,L)
                        target_mask=target_mask,          # (B,K,L)
                        coeffs=coeffs,                    # (B,K,L)
                        samples=samples,                  # (B,n_samples,K,L)
                        trajectories=trajectories,
                        batch_idx=0,
                        show_sample_ids=(0,),             # 先只看一条最清楚
                        save_path=f"./pictures/ddim_traj_missing_only_aqi_batch_{batch_idx}.pdf",
                        title="TurboDTI-S1 Trajectory in 2D (Missing Only) - AQI"
                    )
                #############################################

                samples = samples.permute(0,1,3,2).to(self.device) #(B,n_samples,L,K)
                # samples_plain = samples_plain.permute(0,1,3,2).to(self.device) #(B,n_samples,L,K)
                # samples_golden = samples_golden.permute(0,1,3,2).to(self.device) #(B,n_samples,L,K)
                
                c_target = observed_data.permute(0,2,1)
                eval_points = target_mask.permute(0,2,1)
                observed_points = observed_mask.permute(0,2,1)

                #使用 eval_points 掩码选择对应位置的样本值
                selected_samples = samples * eval_points.unsqueeze(1)  # (B, n_samples, L, K)
                # selected_samples_plain = samples_plain * eval_points.unsqueeze(1)  # (B, n_samples, L, K)
                # selected_samples_golden = samples_golden * eval_points.unsqueeze(1)  # (B, n_samples, L, K)

                # 计算 n_samples 维度上的方差，即每个 (B, L, K) 位置的方差
                variance = selected_samples.var(dim=1, unbiased=False)  # (B, L, K)
                # print(variance)
            

                # 假设 samples 的形状为 [B, n, K, L]，你要对 dim=1 进行计算
                # biweight_mean = tukey_biweight(samples, dim=1,c=4.685,observed_data=observed_data)
                # final_sample = biweight_mean

                samples_median = samples.median(dim=1).values
                final_sample = samples_median
                #torch.save(final_sample.detach().cpu(), path)
                # samples_median_plain = samples_plain.median(dim=1).values
                # final_sample_plain = samples_median_plain
                # samples_median_golden = samples_golden.median(dim=1).values
                # final_sample_golden = samples_median_golden
                
                
                # quantile_value = 0.75  # 选择25%分位数
                # samples_quantile = torch.quantile(samples, quantile_value, dim=1)
                #final_sample = samples_quantile        

                #对 samples 的第一个维度（样本数）进行 Cauchy 损失估计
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
                
                # ############################
                # # mean = mean_itp(observed_data,cond_mask)
                # # mean_fft = torch.fft.rfft(mean)
                # coeffs_fft = torch.fft.rfft(coeffs)
                # observed_data_fft = torch.fft.rfft(observed_data)
                # misssing_data_fft = torch.fft.rfft(observed_data*cond_mask)
                # sample_fft = torch.fft.rfft((1-cond_mask)*samples.permute(0,1,3,2).median(dim=1).values+cond_mask*observed_data)
                # print(observed_data_fft.shape)
                # # 计算幅度谱
                # coeffs_mag = torch.abs(coeffs_fft)
                # observed_mag = torch.abs(observed_data_fft)
                # sample_mag = torch.abs(sample_fft)

                # # 划分高频和低频
                # freq_len = coeffs_mag.shape[-1]  # 19
                # split_idx = freq_len // 2  # 9，索引 0-9 为低频，10-18 为高频

                # # 分割函数
                # def split_freq(mag):
                #     low_freq = mag[..., :split_idx]  # 低频，形状 (16, 36, 9)
                #     high_freq = mag[..., split_idx:]  # 高频，形状 (16, 36, 10)
                #     return low_freq, high_freq

                # # 分割幅度谱
                # coeffs_low, coeffs_high = split_freq(coeffs_mag)
                # observed_low, observed_high = split_freq(observed_mag)
                # sample_low, sample_high = split_freq(sample_mag)

                # # 计算 MAE
                # def compute_mae(x, y):
                #     return torch.mean(torch.abs(x - y))

                # # 计算 coeffs_fft 与 observed_data_fft 的 MAE
                # coeffs_low_mae = compute_mae(coeffs_low, observed_low)
                # coeffs_high_mae = compute_mae(coeffs_high, observed_high)

                # # 计算 sample_fft 与 observed_data_fft 的 MAE
                # sample_low_mae = compute_mae(sample_low, observed_low)
                # sample_high_mae = compute_mae(sample_high, observed_high)

                # # 输出结果
                # print("MAE between coeffs_fft and observed_data_fft:")
                # print(f"Low frequency: {coeffs_low_mae.item():.4f}")
                # print(f"High frequency: {coeffs_high_mae.item():.4f}")

                # print("\nMAE between sample_fft and observed_data_fft:")
                # print(f"Low frequency: {sample_low_mae.item():.4f}")
                # print(f"High frequency: {sample_high_mae.item():.4f}")
                # # print("线性插值的传输代价:",self.compute_transport_cost(coeffs_fft,observed_data_fft))
                # # print("未经插值时的传输代价:",self.compute_transport_cost(misssing_data_fft,observed_data_fft))
                # # print("扩散插补的传输代价:",self.compute_transport_cost(sample_fft,observed_data_fft))
                # # print("平均插值传输代价:",self.compute_transport_cost(mean_fft,observed_data_fft))
                # print("扩散插补mae:",mae_current.sum().item()/eval_points.sum().item())
                # print("线性插补mae:",mae_current_coeff.sum().item()/eval_points.sum().item())
                
                ############################

            # # 计算 MAE 误差
            # mae_current = (
            #     torch.abs((trimmed_mean - c_target) * eval_points)
            # ) * scaler

            # # 计算 MSE 误差
            # mse_current = (
            #     ((trimmed_mean - c_target) * eval_points) ** 2
            # ) * (scaler ** 2)

           
            # b, n_samples, l, k = samples.shape

            # for k_idx in range(k):
            #     plt.figure()  # 为每个维度 k 创建一个图
                
            #     # 展平 samples_median 中的对应维度数据，得到 [b*l] 形状的时间序列
            #     flattened_median_data = ((samples_median*(1-cond_mask.permute(0,2,1))+c_target*cond_mask.permute(0,2,1))*scaler+mean_scaler)[:, :, k_idx].reshape(b * l).cpu().numpy()
            #     flattened_true_data = (c_target*scaler+mean_scaler)[:, :, k_idx].reshape(b * l).cpu().numpy()

            #     # 展平 samples 中的对应维度数据，选择一个样本，例如第一个样本来展示
            #     for i in range(n_samples):
            #         flattened_samples_data = ((samples[:, i, :, :]*(1-cond_mask.permute(0,2,1))+c_target*cond_mask.permute(0,2,1))*scaler+mean_scaler)[:, :, k_idx].reshape(b * l).cpu().numpy()
            #         # 绘制 samples 的曲线（例如第一个样本的）
            #         plt.plot(range(b * l), flattened_samples_data,  color='red', linestyle='--')
            #     # 绘制 samples_median 的曲线
            #     plt.plot(range(b * l), flattened_median_data, label=f'Median of Sample (k={k_idx})', color='blue')
            #     plt.plot(range(b * l), flattened_true_data, label=f'Observed data (k={k_idx})', color='green')
                
                
                
            #     # 设置标题和标签
            #     plt.title(f'Plot for k={k_idx}')
            #     plt.xlabel('Time Steps (b * l)')
            #     plt.ylabel('Values')
            #     plt.legend()
                
            #     # 保存图像到文件，使用合适的文件名
            #     plt.savefig(f'/home/duanlei/AccPriSTI/pictures/plot_k_{k_idx}.png')  # 保存为 PNG 格式的图片
            #     plt.close()  # 关闭当前图像，防止内存占用过多

            # 设置保存图片的路径
            # save_path = "/home/duanlei/AccPriSTI/plots"

            # # 循环遍历所有的B和K来绘图
            # B, K, L = coeffs.shape
            # for b_idx in range(B):
            #     for k_idx in range(K):
            #         self.plot_and_save_graph(coeffs*scaler+mean_scaler, final_sample*scaler+mean_scaler, mae_current, save_path, b_idx, k_idx)

            # print(f"batch{self.cnt}")
            # print("mae_plain:",mae_current_plain.sum().item()/eval_points.sum().item())
            # print("mae_golden:",mae_current_golden.sum().item()/eval_points.sum().item())
            self.total_var += variance.sum().item()
            self.total_mae += mae_current.sum().item()
            self.total_mse += mse_current.sum().item()
            self.total_mre += mre_current.sum().item()
            self.evalpoints_total += eval_points.sum().item()
            #print(batch_idx,mae_current.sum().item()/eval_points.sum().item())
            # 根据MRE创建mask
            # threshold = 0.01  # 设定MRE的阈值
         
            # small_mre_mask = (mre_current <= threshold).int().permute(0,2,1)  # 小于等于阈值的位置设为1，其余为0
        
         
            
            # batch_mask = cond_mask.int() | (1 - small_mre_mask)  # 如果MRE小于等于阈值，则mask置为0，否则保留eval_points的值
            # batch_mask[observed_mask==0] = 0
            # # print("cond_mask")
            # # print(cond_mask)
            # # print("batch_mask")
            # # print(batch_mask)
            # #print(cond_mask<=batch_mask)
            # # 单独保存当前batch的mask
            # save_path = f"/home/duanlei/AccPriSTI/mask_saved/small_mre_masks_batch_{self.cnt}.pt"
            # torch.save(batch_mask.detach().cpu(), save_path)
            # 可视化前几个 batch
            if batch_idx < 3:
                self.visualize_ddpm_vs_gt(
                    gt=c_target,
                    pred=final_sample,
                    eval_mask=eval_points,
                    obs_mask=observed_points,
                    scaler=scaler,
                    mean_scaler=mean_scaler,
                    batch_idx=batch_idx,
                    save_dir="./pictures",
                )
            self.cnt += 1  # 增加计数器以确保每个batch有唯一的文件名
        
    def on_test_epoch_end(self):
        
        
        print(self.evalpoints_total)
        MAE = self.total_mae / self.evalpoints_total
        MSE = self.total_mse / self.evalpoints_total
        MRE = self.total_mre / self.evalpoints_total
        avg_latency = self.total_latency / (self.batch_count-1)  # 平均延迟（秒）
        flops = self.total_flops # 平均 FLOPS
        
        # logs
        self.log('test_MAE', MAE)
        self.log('test_MSE', MSE)
        self.log('test_MRE', MRE)
      

        self.MAE = MAE
        self.MSE = MSE
        self.MRE = MRE

        print(f"Test Set Average MAE: {MAE}")
        print(f"Test Set Average MSE: {MSE}")
        print(f"Test Set Average MRE: {MRE}")
        print(f"Test Set Average Latency: {avg_latency:.6f} seconds")
        print(f"Test Set Average FLOPS: {flops / 1e9:.6f} GFLOPS")  # 转换为 GFLOPS
      
        pass

    def compute_transport_cost(self,fft_1,fft_2):
        B = fft_1.size(0)
        dropout = nn.Dropout(p=0.1)
        M = (dropout(((fft_1.flatten(1)[:,None,:])-(fft_2.flatten(1)[None,:,:])).abs())).sum(-1)
        M = M/M.max()
        a,b = torch.ones((B,),device=self.device)/B,torch.ones((B,),device=self.device)/B
        pi = ot.unbalanced.mm_unbalanced(a,b,M,reg_m=1.0,c=None,reg=0,div='kl',G0=None,numItermax=1000,stopThr=1e-9).detach()
        return (pi*M).sum()

    def compute_coeffs(self,observed_data,cond_mask):
        """
        输入: input_tensor 形状为 (B, K, L)
        输出: coeffs 形状为 (B, K, L)
        """
        B, K, L = observed_data.shape

        # 调整维度为 (B, L, K)
        observed_data = observed_data.permute(0, 2, 1)  # (B, L, K)
        cond_mask = cond_mask.permute(0,2,1)
        # 初始化一个列表，用于存储每个批次的插值结果
        coeffs_list = []

        # 对每个批次计算插值
        for i in range(B):
            # 获取当前批次的数据 (L, K)
            batch_data = observed_data[i]  # (L, K)
            batch_mask = cond_mask[i]
            # 计算插值
            tmp_data = torch.tensor(batch_data).to(torch.float64)
            itp_data =  torch.where(batch_mask==0,float('nan'),tmp_data).to(torch.float32)

            itp_data = torchcde.linear_interpolation_coeffs(
                itp_data.permute(1,0).unsqueeze(-1).squeeze(-1).permute(1,0)
            )

            # 将结果添加到列表中
            coeffs_list.append(itp_data)

        # 将列表堆叠为一个张量 (B, L, K)
        coeffs = torch.stack(coeffs_list, dim=0)  # (B, L, K)

        # 恢复维度为 (B, K, L)
        coeffs = coeffs.permute(0, 2, 1)  # (B, K, L)

        return coeffs    
    def compute_cosine(self,observed_data,cond_mask,side_info,n_samples,itp_info,observed_mask):
        # x0 observed_data xT noise x0_T 由xT预测的x0
        non_zero_elements = observed_data[cond_mask==0].cpu()
        result_vector = non_zero_elements.numpy()
        

        xT = torch.randn_like(observed_data)
        non_zero_elements_xT = xT[cond_mask==0].cpu()
        result_vector_xT = non_zero_elements_xT.numpy()
        

        T = self.generator.num_steps - 1
        diff_input = ((1 - cond_mask) * xT).unsqueeze(1)  # (B,1,K,L)
        predicted_epsilon = self.generator.diffmodel(diff_input,torch.tensor([T]).to(self.device),side_info,itp_info,cond_mask)
        coeff1_T = 1/(self.generator.alpha_torch[T])**0.5
        coeff2_T = (1-self.generator.alpha_torch[T])**0.5
        x0_T = coeff1_T*(xT-coeff2_T*predicted_epsilon)
        t = 77
        alpha_t = self.generator.alpha_torch[t]
        noise = torch.randn_like(observed_data)
        xt = alpha_t**0.5*x0_T + (1-alpha_t)**0.5*noise
        diff_input = ((1 - cond_mask) * xt).unsqueeze(1)  # (B,1,K,L)
        predicted_epsilon = self.generator.diffmodel(diff_input,torch.tensor([t]).to(self.device),side_info,itp_info,cond_mask)
        coeff1_t = 1/(self.generator.alpha_torch[t])**0.5
        coeff2_t = (1-self.generator.alpha_torch[t])**0.5
        x0_t = coeff1_t*(xt-coeff2_t*predicted_epsilon)
        x0_t = x0_t*(1-cond_mask)
        non_zero_elements_x0t = x0_t[cond_mask==0].cpu()
        result_vector_x0t = non_zero_elements_x0t.numpy()
        xt = xt*(1-cond_mask)
        non_zero_elements_xt = xt[cond_mask==0].cpu()
        result_vector_xt = non_zero_elements_xt.numpy()

        x0_T = x0_T*(1-cond_mask)
        non_zero_elements_x0T = x0_T[cond_mask==0].cpu()
        result_vector_x0T = non_zero_elements_x0T.numpy()

        xT = xT*(1-cond_mask)
        non_zero_elements_xT = xT[cond_mask==0].cpu()
        result_vector_xT = non_zero_elements_xT.numpy()
        

        vec1 = result_vector - result_vector_x0T
        vec2 = result_vector_xT - result_vector_x0T

        # vec1 = result_vector - result_vector_xT
        # vec2 = result_vector_x0T - result_vector_xT

        # vec1 = result_vector_xt - result_vector
        # vec2 = result_vector_x0t - result_vector

        # vec1 = result_vector_xT - result_vector
        # vec2 = result_vector_x0T - result_vector
        dot_product = np.dot(vec1, vec2)
        norm_1 = np.linalg.norm(vec1)
        norm_2 = np.linalg.norm(vec2)
        cosine_similarity = dot_product / (norm_1 * norm_2)
        print(cosine_similarity)
        return 0
    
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

                t_minus1 = max(0, t - self.skipping_steps)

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
                if t_minus1 > 25 :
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
                    #x0_t_epsilon = cond_mask*observed_data + (1-cond_mask)*x0_t_epsilon 

                    # if i < n_samples/2:
                    #     scale = -1
                    # else:
                    #     scale = 1
                    scale = 1
                    noise = torch.randn_like(current_sample)
                    alpha_t_minus1 = self.generator.alpha_torch[t_minus1] #实际上是alpha杠
                    xt_minus1 = (alpha_t_minus1**0.5)*x0_t_epsilon + scale*(1.0 - alpha_t_minus1)**0.5*noise
                    if t_minus1 > 25:
                        current_sample = xt_minus1
                    else:
                        # noise = torch.randn_like(current_sample)
                        # alpha_t_minus1 = self.generator.alpha_torch[t_minus1] #实际上是alpha杠
                        # current_sample = x0_t_epsilon + (1.0 - alpha_t_minus1)**0.5*noise
                        current_sample = x0_t_epsilon
                    # if t_minus1==0:
                    #     current_sample = x0_t_epsilon
                    # else:
                    #     current_sample = xt_minus1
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
    
    def test_float(self, observed_data, cond_mask, side_info, n_samples,itp_info,consis_flag,phased_flag,observed_mask=None):
        t = 5.5
        current_sample = torch.randn_like(observed_data)      
        diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
        predicted = self.generator.diffmodel(diff_input,torch.tensor(t).to(self.device), side_info, itp_info,cond_mask) 
        return predicted
    ##################################################################################
    def _to_numpy(self, x):
        if torch.is_tensor(x):
            return x.detach().cpu().float().numpy()
        return np.asarray(x, dtype=np.float32)


    def _flatten_missing_only(self, x, missing_mask):
        """
        x: (K, L)
        missing_mask: (K, L), 1 表示需要评估/插补的位置
        return: (num_missing,)
        """
        x = self._to_numpy(x)
        missing_mask = self._to_numpy(missing_mask).astype(bool)
        vec = x[missing_mask]
        if vec.size == 0:
            raise ValueError("missing_mask 没有有效位置，无法做 missing-only 可视化")
        return vec.reshape(-1)


    def _masked_mae_numpy(self, pred, target, mask, scaler=None):
        """
        pred, target, mask: numpy arrays with shape (K, L)
        scaler: shape (K,) or (K,1) or None
        按你 test_step 的口径，乘 scaler 后计算绝对误差平均
        """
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
        consis_flag,
        phased_flag,
        observed_mask=None,
    ):
        """
        返回:
        {
            "samples": (B, n_samples, K, L),
            "trajectories": list[n_samples], 每个元素:
            {
                "x_t": [Tensor(B,K,L), ...],
                "x0_t": [Tensor(B,K,L), ...],
                "x_tminus1": [Tensor(B,K,L), ...],
                "t_list": [int, ...],
                "tminus1_list": [int, ...]
            }
        }
        """
        DDIM_seq1 = self.list1.copy()
        DDIM_seq2 = DDIM_seq1[1:] + [0]

        B, K, L = observed_data.shape
        imputed_samples = torch.zeros(B, n_samples, K, L, device=self.device)
        trajectories = []

        for i in range(n_samples):
            current_sample = torch.randn_like(observed_data)

            if consis_flag:
                scale = [1 for _ in range(1000)]
            else:
                scale = [0 for _ in range(1000)]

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

                t_tensor = torch.tensor(float(t), device=self.device)
                t_minus1_tensor = torch.tensor(float(t_minus1), device=self.device)

                t_low_idx = torch.floor(t_tensor).long()
                t_high_idx = torch.ceil(t_tensor).long()
                alpha_t_low = self.generator.alpha_torch[t_low_idx]
                alpha_t_high = self.generator.alpha_torch[t_high_idx]
                alpha_t = alpha_t_low + (alpha_t_high - alpha_t_low) * (t_tensor - t_low_idx)

                tminus1_low_idx = torch.floor(t_minus1_tensor).long()
                tminus1_high_idx = torch.ceil(t_minus1_tensor).long()
                alpha_tminus1_low = self.generator.alpha_torch[tminus1_low_idx]
                alpha_tminus1_high = self.generator.alpha_torch[tminus1_high_idx]
                alpha_tminus1 = alpha_tminus1_low + (alpha_tminus1_high - alpha_tminus1_low) * (t_minus1_tensor - tminus1_low_idx)

                # 1) 当前状态 x_t
                traj["x_t"].append(current_sample.detach().clone())
                traj["t_list"].append(int(t))
                traj["tminus1_list"].append(int(t_minus1))

                # 2) 模型预测
                diff_input = ((1 - cond_mask) * current_sample).unsqueeze(1)  # (B,1,K,L)
                predicted = self.generator.diffmodel(
                    diff_input,
                    torch.tensor(t).to(self.device),
                    side_info,
                    itp_info,
                    cond_mask,
                )

                # 3) x0_t
                X0_t = (current_sample - predicted * ((1 - alpha_t) ** 0.5)) / (alpha_t ** 0.5)
                traj["x0_t"].append(X0_t.detach().clone())

                # 4) x_{t-1}
                eta_star = (1 - alpha_tminus1) ** 0.5 / (
                    (1 - (alpha_t / alpha_tminus1)) * ((1 - alpha_tminus1) / (1 - alpha_t))
                ) ** 0.5
                eta = eta_star * scale[s]
                c1 = eta * ((1 - (alpha_t / alpha_tminus1)) * ((1 - alpha_tminus1) / (1 - alpha_t))) ** 0.5
                c2 = max(0, ((1 - alpha_tminus1) - c1 ** 2) ** 0.5)

                noise = torch.randn_like(current_sample)
                x_tminus1 = (alpha_tminus1 ** 0.5) * X0_t + c2 * predicted + c1 * noise
                traj["x_tminus1"].append(x_tminus1.detach().clone())

                # 5) 更新 current_sample，逻辑与原 DDIMimpute 一致
                if phased_flag:
                    if t_minus1 > 20:
                        current_sample = x_tminus1
                    else:
                        current_sample = X0_t
                else:
                    if t_minus1 > 0:
                        current_sample = x_tminus1
                    else:
                        current_sample = X0_t

            imputed_samples[:, i] = current_sample.detach()
            trajectories.append(traj)

        return {
            "samples": imputed_samples,   # (B, n_samples, K, L)
            "trajectories": trajectories
        }


    def visualize_ddpm_vs_gt(self, gt, pred, eval_mask, obs_mask, scaler, mean_scaler,
                              batch_idx, save_dir="./pictures", sample_idx=0):
        """
        可视化 DDPM 教师模型插补结果与真值的对比。
        gt, pred: (B,L,K) normalized
        eval_mask: (B,L,K)  缺失且需要评估的位置为1
        obs_mask:  (B,L,K)  所有观测位置为1
        """
        os.makedirs(save_dir, exist_ok=True)

        s = scaler.cpu()
        m = mean_scaler.cpu()
        gt_np   = (gt[sample_idx].cpu()   * s + m).numpy()   # (L,K)
        pred_np = (pred[sample_idx].cpu() * s + m).numpy()   # (L,K)
        eval_np = eval_mask[sample_idx].cpu().numpy()          # (L,K)

        L, K = gt_np.shape

        # ============ 图1: 热力图对比 (GT / DDPM / |Error|) ============
        fig, axes = plt.subplots(1, 3, figsize=(20, 5))
        fig.subplots_adjust(left=0.06, right=0.97, top=0.82, bottom=0.14, wspace=0.35)

        gt_missing   = np.where(eval_np > 0, gt_np,   np.nan)
        pred_missing = np.where(eval_np > 0, pred_np, np.nan)
        err_missing  = np.where(eval_np > 0, np.abs(gt_np - pred_np), np.nan)

        vmin = np.nanmin(gt_missing) if np.any(eval_np > 0) else 0
        vmax = np.nanmax(gt_missing) if np.any(eval_np > 0) else 1

        def _imshow(ax, data, title, cmap, vmin=None, vmax=None):
            im = ax.imshow(data.T, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(title, fontsize=12, pad=8)
            ax.set_xlabel("Time step", fontsize=10)
            ax.set_ylabel("Sensor", fontsize=10)
            cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.ax.tick_params(labelsize=8)

        _imshow(axes[0], gt_missing,   "Ground Truth (missing only)",  "viridis", vmin, vmax)
        _imshow(axes[1], pred_missing, "FreeCMS Imputation (missing only)","viridis", vmin, vmax)
        _imshow(axes[2], err_missing,  "|Error| (missing only)",        "Reds")

        fig.suptitle(f"AQI FreeCMS — Batch {batch_idx}", fontsize=14, fontweight="bold")
        plt.savefig(f"{save_dir}/freecms_heatmap_aqi_batch_{batch_idx}.pdf", dpi=200)
        plt.close(fig)

        # ============ 图2: 每个传感器单独画时序对比 ============
        sensor_dir = f"{save_dir}/freecms_sensors_batch_{batch_idx}"
        os.makedirs(sensor_dir, exist_ok=True)

        time_axis = np.arange(L)
        for k in range(K):
            mask_k = eval_np[:, k].astype(bool)
            if mask_k.sum() == 0:
                continue

            fig_s, ax = plt.subplots(figsize=(9, 4))
            fig_s.subplots_adjust(left=0.09, right=0.97, top=0.85, bottom=0.16)

            ax.plot(time_axis, gt_np[:, k], color="gray", linewidth=1.0, alpha=0.5, label="GT (all)")

            gt_miss   = np.where(mask_k, gt_np[:, k],   np.nan)
            pred_miss = np.where(mask_k, pred_np[:, k], np.nan)

            ax.plot(time_axis, gt_miss,   "o-",  color="tab:blue", markersize=5, linewidth=1.5, label="GT (missing)")
            # ax.plot(time_axis, pred_miss, "s--", color="tab:red",  markersize=5, linewidth=1.5, label="DDPM (missing)")
            ax.plot(time_axis, pred_miss, "s--", color="tab:red",  markersize=5, linewidth=1.5, label="TurboDTI-S1 (missing)")

            for t in range(L):
                if mask_k[t]:
                    ax.axvspan(t - 0.5, t + 0.5, color="lightyellow", alpha=0.4)

            mae_k = np.nanmean(np.abs(gt_np[:, k] - pred_np[:, k])[mask_k])
            ax.set_title(f"Sensor {k}  (MAE={mae_k:.2f}, #miss={int(mask_k.sum())})", fontsize=12, pad=6)
            ax.set_xlabel("Time step", fontsize=10)
            ax.set_ylabel("Value", fontsize=10)
            ax.legend(fontsize=9, loc="upper right", framealpha=0.8)
            ax.grid(True, alpha=0.3)
            ax.margins(x=0.01)

            plt.savefig(f"{sensor_dir}/sensor_{k}.pdf", dpi=200)
            plt.close(fig_s)

        print(f"[Vis] Saved batch {batch_idx} FreeCMS heatmap + {K} sensor plots to {save_dir}/")

    # def visualize_ddim_trajectory_2d_missing_only(
    #     self,
    #     observed_data,      # (B,K,L)
    #     target_mask,        # (B,K,L), 1 表示待评估/插补位置
    #     coeffs,             # (B,K,L)
    #     samples,            # (B,n_samples,K,L)
    #     trajectories,       # from DDIMimpute_with_trajectory
    #     batch_idx=0,
    #     show_sample_ids=(0,),
    #     save_path="./pictures/ddim_traj_missing_only.pdf",
    #     title="DDIM Trajectory in 2D (Missing Only)",
    #     annotate_step=True,         # 是否标注 step 编号
    #     arrow_mutation_scale=16,    # 箭头大小
    # ):

    #     true_ts = observed_data[batch_idx]                # (K,L)
    #     coeff_ts = coeffs[batch_idx]                      # (K,L)
    #     missing_mask = (target_mask[batch_idx] > 0).float()
    #     final_samples = samples[batch_idx]                # (n_samples,K,L)
    #     aggregate = final_samples.median(dim=0).values    # (K,L)

    #     # MAE，按 test_step 口径乘 scaler
    #     coeff_mae = self._masked_mae_numpy(
    #         coeff_ts,
    #         true_ts,
    #         missing_mask,
    #         scaler=self.train_std
    #     )
    #     agg_mae = self._masked_mae_numpy(
    #         aggregate,
    #         true_ts,
    #         missing_mask,
    #         scaler=self.train_std
    #     )

    #     all_vecs = []
    #     meta = []

    #     # 静态点
    #     all_vecs.append(self._flatten_missing_only(true_ts, missing_mask))
    #     meta.append({"type": "true", "label": "True"})

    #     all_vecs.append(self._flatten_missing_only(coeff_ts, missing_mask))
    #     meta.append({"type": "coeffs", "label": "Coeffs"})

    #     all_vecs.append(self._flatten_missing_only(aggregate, missing_mask))
    #     meta.append({"type": "aggregate", "label": "Aggregate(median)"})

    #     for sid in range(final_samples.shape[0]):
    #         all_vecs.append(self._flatten_missing_only(final_samples[sid], missing_mask))
    #         meta.append({
    #             "type": "final_sample",
    #             "sample_id": sid,
    #             "label": f"final_{sid}"
    #         })

    #     # 轨迹点：x_t, x0_t, x_tminus1
    #     for sid in show_sample_ids:
    #         traj = trajectories[sid]
    #         for step_idx in range(len(traj["x_t"])):
    #             all_vecs.append(self._flatten_missing_only(traj["x_t"][step_idx][batch_idx], missing_mask))
    #             meta.append({
    #                 "type": "x_t",
    #                 "sample_id": sid,
    #                 "step_idx": step_idx,
    #                 "t": traj["t_list"][step_idx]
    #             })

    #             all_vecs.append(self._flatten_missing_only(traj["x0_t"][step_idx][batch_idx], missing_mask))
    #             meta.append({
    #                 "type": "x0_t",
    #                 "sample_id": sid,
    #                 "step_idx": step_idx,
    #                 "t": traj["t_list"][step_idx]
    #             })

    #             all_vecs.append(self._flatten_missing_only(traj["x_tminus1"][step_idx][batch_idx], missing_mask))
    #             meta.append({
    #                 "type": "x_tminus1",
    #                 "sample_id": sid,
    #                 "step_idx": step_idx,
    #                 "t": traj["tminus1_list"][step_idx]
    #             })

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

    #     # 先画静态参考点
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

    #     # 再按 x_t -> x0_t -> x_tminus1 的顺序画箭头
    #     for sid in show_sample_ids:
    #         traj_len = len(trajectories[sid]["x_t"])
    #         for step_idx in range(traj_len):
    #             idx_xt = next(
    #                 i for i, m in enumerate(meta)
    #                 if m["type"] == "x_t" and m["sample_id"] == sid and m["step_idx"] == step_idx
    #             )
    #             idx_x0t = next(
    #                 i for i, m in enumerate(meta)
    #                 if m["type"] == "x0_t" and m["sample_id"] == sid and m["step_idx"] == step_idx
    #             )
    #             idx_xtm1 = next(
    #                 i for i, m in enumerate(meta)
    #                 if m["type"] == "x_tminus1" and m["sample_id"] == sid and m["step_idx"] == step_idx
    #             )

    #             p_xt = Z[idx_xt]
    #             p_x0t = Z[idx_x0t]
    #             p_xtm1 = Z[idx_xtm1]

    #             # x_t -> x0_t：实线箭头
    #             plt.annotate(
    #                 "",
    #                 xy=(p_x0t[0], p_x0t[1]),
    #                 xytext=(p_xt[0], p_xt[1]),
    #                 arrowprops=dict(
    #                     arrowstyle="-|>",
    #                     lw=2.0,
    #                     alpha=0.95,
    #                     mutation_scale=arrow_mutation_scale,
    #                     shrinkA=8,
    #                     shrinkB=8,
    #                 ),
    #                 zorder=6,
    #             )

    #             # x0_t -> x_tminus1：虚线箭头
    #             plt.annotate(
    #                 "",
    #                 xy=(p_xtm1[0], p_xtm1[1]),
    #                 xytext=(p_x0t[0], p_x0t[1]),
    #                 arrowprops=dict(
    #                     arrowstyle="-|>",
    #                     lw=2.0,
    #                     linestyle="--",
    #                     alpha=0.95,
    #                     mutation_scale=arrow_mutation_scale,
    #                     shrinkA=8,
    #                     shrinkB=8,
    #                 ),
    #                 zorder=6,
    #             )

    #             # 点
    #             plt.scatter(
    #                 p_xt[0], p_xt[1],
    #                 s=52, alpha=0.92, zorder=7
    #             )  # x_t：圆点

    #             plt.scatter(
    #                 p_x0t[0], p_x0t[1],
    #                 marker="x", s=62, alpha=0.95, zorder=8
    #             )  # x0_t：叉号

    #             plt.scatter(
    #                 p_xtm1[0], p_xtm1[1],
    #                 marker="o", s=30, alpha=0.75, zorder=7
    #             )  # x_tminus1：小圆点

    #             # 可选：标 step 编号，标在 x_t 附近
    #             if annotate_step:
    #                 plt.annotate(
    #                     f"{step_idx}",
    #                     xy=(p_xt[0], p_xt[1]),
    #                     xytext=(6, 6),              # 相对点偏移，单位是 points
    #                     textcoords="offset points",
    #                     fontsize=8,
    #                     alpha=0.85,
    #                     ha="left",
    #                     va="bottom",
    #                     bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.7, edgecolor="none")
    #                 )

    #     # 把误差写到图上
    #     info_text = f"Coeff MAE: {coeff_mae:.4f}\nAggregate MAE: {agg_mae:.4f}"
    #     plt.gca().text(
    #         0.02, 0.98, info_text,
    #         transform=plt.gca().transAxes,
    #         fontsize=11,
    #         verticalalignment="top",
    #         bbox=dict(boxstyle="round", facecolor="white", alpha=0.88)
    #     )

    #     plt.title(title)
    #     plt.xlabel("PCA-1")
    #     plt.ylabel("PCA-2")
    #     plt.grid(alpha=0.25)

    #     plt.legend(
    #         fontsize=9,
    #         loc="upper center",
    #         bbox_to_anchor=(0.5, -0.08),
    #         ncol=4,
    #         frameon=True
    #     )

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
    def DDIMimpute(self, observed_data, cond_mask, side_info, n_samples,itp_info,consis_flag,phased_flag,observed_mask=None):
        # speed_up =20
        # DDIM_seq1 = []
        # for i in range(self.generator.num_steps-1 ,0 , -speed_up):
        #     DDIM_seq1.append(i)  f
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
            current_sample_1 = torch.randn_like(observed_data)     
            #current_sample = noise_a  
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
                    alpha_tminus1_low = self.generator.alpha_torch[tminus1_low_idx]
                    alpha_tminus1_high = self.generator.alpha_torch[tminus1_high_idx]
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
                    alpha_t_low = self.generator.alpha_torch[t_low_idx]
                    alpha_t_high = self.generator.alpha_torch[t_high_idx]
                    alpha_t = alpha_t_low + (alpha_t_high-alpha_t_low)*(t-t_low_idx)

                    tminus1_low_idx = torch.floor(t_minus1).long()
                    tminus1_high_idx = torch.ceil(t_minus1).long()
                    alpha_tminus1_low = self.generator.alpha_torch[tminus1_low_idx]
                    alpha_tminus1_high = self.generator.alpha_torch[tminus1_high_idx]
                    alpha_tminus1 = alpha_tminus1_low + (alpha_tminus1_high-alpha_tminus1_low)*(t_minus1-tminus1_low_idx)
                    
                
                
                    ### start here for xt-->x0-->xt-1
                    diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                    predicted = self.generator.diffmodel(diff_input,torch.tensor(t).to(self.device), side_info, itp_info,cond_mask)
                    X0_t = (current_sample-predicted*((1-alpha_t)**0.5))/(alpha_t**0.5)

                    # diff_input_1 = ((1-cond_mask)*current_sample_1).unsqueeze(1) #(B,1,K,L)
                    # predicted_1 = self.generator.diffmodel(diff_input_1,torch.tensor(t).to(self.device), side_info, itp_info,cond_mask)
                    # X0_t_1 = (current_sample_1-predicted_1*((1-alpha_t)**0.5))/(alpha_t**0.5)
                    # eval_points = observed_mask - cond_mask
                    # mae_1 = (
                    # torch.abs((X0_t-observed_data)*eval_points)
                    # ).sum().item()
                    # mae_2 = (
                    # torch.abs((X0_t_1-observed_data)*eval_points)
                    # ).sum().item()
                    # if mae_1 < mae_2:
                    #     X0_t = X0_t
                    # else:
                    #     X0_t = X0_t_1

                    
                    ### here we get x0 from xt
                    ### eta 暂时取0
                    # if t_minus1 > 0:
                    # eta_star = (1 - self.generator.alpha_torch[t_minus1])**0.5/((1-(self.generator.alpha_torch[t]/self.generator.alpha_torch[t_minus1]))*((1-self.generator.alpha_torch[t_minus1])/(1-self.generator.alpha_torch[t])))**0.5
                    # eta = eta_star*scale[s]
                    # c1 = (
                    #         eta * ((1-(self.generator.alpha_torch[t]/self.generator.alpha_torch[t_minus1]))*((1-self.generator.alpha_torch[t_minus1])/(1-self.generator.alpha_torch[t])))**0.5
                    # )
                    # c2 = max(0,((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5)
                    # noise = torch.randn_like(current_sample)
                    # x_tminus1 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted + c1*noise
                    eta_star = (1 - alpha_tminus1)**0.5/((1-(alpha_t/alpha_tminus1))*((1-alpha_tminus1)/(1-alpha_t)))**0.5
                    eta = eta_star*scale[s]
                    #eta = 1
                    c1 = (
                            eta * ((1-(alpha_t/alpha_tminus1))*((1-alpha_tminus1)/(1-alpha_t)))**0.5
                    )
                    c2 = max(0,((1 - alpha_tminus1) - c1**2)**0.5)
                    noise = torch.randn_like(current_sample)                     
                    x_tminus1 = (alpha_tminus1**0.5)*X0_t + c2*predicted + c1*noise
                    #x_tminus1 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c1*noise
                    #x_tminus1 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + (1-self.generator.alpha_torch[t_minus1])**0.5*noise
                    ### end here for x_t-1 has been acquired
                    
                    #really important
                    #current_sample = x_tminus1
                    if phased_flag:
                        if t_minus1 > 20:
                            current_sample = x_tminus1
                        # else:
                        #     c2 = ((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5
                        #     current_sample = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted
                        else :
                            current_sample = X0_t
                    else:
                        if t_minus1 > 0:
                            current_sample = x_tminus1
                        # else:
                        #     c2 = ((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5
                        #     current_sample = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted
                        else :
                            current_sample = X0_t
                    # current_sample = X0_t
                    # current_sample_1 = x_tminus1

                    
            imputed_samples[:, i] = current_sample.detach()
        return imputed_samples
    
    def  GuidedDDIMimpute(self, observed_data, cond_mask, side_info, n_samples,itp_info,consis_flag,phased_flag,observed_mask=None):
        guided_samples =  self.DDIMimpute(observed_data,cond_mask,side_info,n_samples=5,itp_info=itp_info,consis_flag=consis_flag,phased_flag=phased_flag)
        itp_info = guided_samples.median(dim=1).values* (1-cond_mask) + observed_data*cond_mask
        itp_info = itp_info.unsqueeze(1)  # (B,1,K,L)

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
            current_sample_1 = torch.randn_like(observed_data)     
            #current_sample = noise_a  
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
                    alpha_tminus1_low = self.generator.alpha_torch[tminus1_low_idx]
                    alpha_tminus1_high = self.generator.alpha_torch[tminus1_high_idx]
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
                    alpha_t_low = self.generator.alpha_torch[t_low_idx]
                    alpha_t_high = self.generator.alpha_torch[t_high_idx]
                    alpha_t = alpha_t_low + (alpha_t_high-alpha_t_low)*(t-t_low_idx)

                    tminus1_low_idx = torch.floor(t_minus1).long()
                    tminus1_high_idx = torch.ceil(t_minus1).long()
                    alpha_tminus1_low = self.generator.alpha_torch[tminus1_low_idx]
                    alpha_tminus1_high = self.generator.alpha_torch[tminus1_high_idx]
                    alpha_tminus1 = alpha_tminus1_low + (alpha_tminus1_high-alpha_tminus1_low)*(t_minus1-tminus1_low_idx)
                    
                
                
                    ### start here for xt-->x0-->xt-1
                    diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                    predicted = self.generator.diffmodel(diff_input,torch.tensor(t).to(self.device), side_info, itp_info,cond_mask)
                    X0_t = (current_sample-predicted*((1-alpha_t)**0.5))/(alpha_t**0.5)

                    # diff_input_1 = ((1-cond_mask)*current_sample_1).unsqueeze(1) #(B,1,K,L)
                    # predicted_1 = self.generator.diffmodel(diff_input_1,torch.tensor(t).to(self.device), side_info, itp_info,cond_mask)
                    # X0_t_1 = (current_sample_1-predicted_1*((1-alpha_t)**0.5))/(alpha_t**0.5)
                    # eval_points = observed_mask - cond_mask
                    # mae_1 = (
                    # torch.abs((X0_t-observed_data)*eval_points)
                    # ).sum().item()
                    # mae_2 = (
                    # torch.abs((X0_t_1-observed_data)*eval_points)
                    # ).sum().item()
                    # if mae_1 < mae_2:
                    #     X0_t = X0_t
                    # else:
                    #     X0_t = X0_t_1

                    
                    ### here we get x0 from xt
                    ### eta 暂时取0
                    # if t_minus1 > 0:
                    # eta_star = (1 - self.generator.alpha_torch[t_minus1])**0.5/((1-(self.generator.alpha_torch[t]/self.generator.alpha_torch[t_minus1]))*((1-self.generator.alpha_torch[t_minus1])/(1-self.generator.alpha_torch[t])))**0.5
                    # eta = eta_star*scale[s]
                    # c1 = (
                    #         eta * ((1-(self.generator.alpha_torch[t]/self.generator.alpha_torch[t_minus1]))*((1-self.generator.alpha_torch[t_minus1])/(1-self.generator.alpha_torch[t])))**0.5
                    # )
                    # c2 = max(0,((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5)
                    # noise = torch.randn_like(current_sample)
                    # x_tminus1 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted + c1*noise
                    eta_star = (1 - alpha_tminus1)**0.5/((1-(alpha_t/alpha_tminus1))*((1-alpha_tminus1)/(1-alpha_t)))**0.5
                    eta = eta_star*scale[s]
                    #eta = 1
                    c1 = (
                            eta * ((1-(alpha_t/alpha_tminus1))*((1-alpha_tminus1)/(1-alpha_t)))**0.5
                    )
                    c2 = max(0,((1 - alpha_tminus1) - c1**2)**0.5)
                    noise = torch.randn_like(current_sample)                     
                    x_tminus1 = (alpha_tminus1**0.5)*X0_t + c2*predicted + c1*noise
                    #x_tminus1 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c1*noise
                    #x_tminus1 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + (1-self.generator.alpha_torch[t_minus1])**0.5*noise
                    ### end here for x_t-1 has been acquired
                    
                    #really important
                    #current_sample = x_tminus1
                    if phased_flag:
                        if t_minus1 > 20:
                            current_sample = x_tminus1
                        # else:
                        #     c2 = ((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5
                        #     current_sample = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted
                        else :
                            current_sample = X0_t
                    else:
                        if t_minus1 > 0:
                            current_sample = x_tminus1
                        # else:
                        #     c2 = ((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5
                        #     current_sample = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted
                        else :
                            current_sample = X0_t
                    # current_sample = X0_t
                    # current_sample_1 = x_tminus1

                    
            imputed_samples[:, i] = current_sample.detach()
        return imputed_samples


    

    def DDIMimpute_list(self, observed_data, cond_mask, side_info, n_samples, itp_info, consis_flag, phased_flag, observed_mask=None):
        # #先密集后疏松
        DDIM_seq1 = self.list1
        DDIM_seq2 = DDIM_seq1[1:]
        DDIM_seq2.append(0)
        # 预先生成一个包含 x 个噪声样本的列表
        noise_list = [torch.randn_like(observed_data) for _ in range(256)]  # 假设生成1000个噪声样本
        B, K, L = observed_data.shape
        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)

        for i in range(n_samples):
            current_sample = torch.randn_like(observed_data)  # 初始化 current_sample
            if consis_flag:
                scale = [1 for i in range(1000)]
            else:
                scale = [0 for i in range(1000)]

            for s in range(0, len(DDIM_seq1)):
                if s <= -1:
                    t_minus1 = DDIM_seq2[s]
                    t_minus1 = torch.tensor(t_minus1)
                    tminus1_low_idx = torch.floor(t_minus1).long()
                    tminus1_high_idx = torch.ceil(t_minus1).long()
                    alpha_tminus1_low = self.generator.alpha_torch[tminus1_low_idx]
                    alpha_tminus1_high = self.generator.alpha_torch[tminus1_high_idx]
                    alpha_tminus1 = alpha_tminus1_low + (alpha_tminus1_high - alpha_tminus1_low) * (t_minus1 - tminus1_low_idx)
                    
                    # 从 pre-defined noise list 中随机选择噪声
                    noise = random.choice(noise_list)
                    current_sample = (alpha_tminus1 ** 0.5) * itp_info.squeeze(1) + (1 - alpha_tminus1) ** 0.5 * noise
                else:
                    t = DDIM_seq1[s]
                    t_minus1 = DDIM_seq2[s]
                    t = torch.tensor(t)
                    t_minus1 = torch.tensor(t_minus1)

                    t_low_idx = torch.floor(t).long()
                    t_high_idx = torch.ceil(t).long()
                    alpha_t_low = self.generator.alpha_torch[t_low_idx]
                    alpha_t_high = self.generator.alpha_torch[t_high_idx]
                    alpha_t = alpha_t_low + (alpha_t_high - alpha_t_low) * (t - t_low_idx)

                    tminus1_low_idx = torch.floor(t_minus1).long()
                    tminus1_high_idx = torch.ceil(t_minus1).long()
                    alpha_tminus1_low = self.generator.alpha_torch[tminus1_low_idx]
                    alpha_tminus1_high = self.generator.alpha_torch[tminus1_high_idx]
                    alpha_tminus1 = alpha_tminus1_low + (alpha_tminus1_high - alpha_tminus1_low) * (t_minus1 - tminus1_low_idx)

                    # 计算 X0_t 并准备噪声
                    diff_input = ((1 - cond_mask) * current_sample).unsqueeze(1)
                    predicted = self.generator.diffmodel(diff_input, torch.tensor(t).to(self.device), side_info, itp_info, cond_mask)
                    X0_t = (current_sample - predicted * ((1 - alpha_t) ** 0.5)) / (alpha_t ** 0.5)

                    # 随机选择噪声
                    noise = random.choice(noise_list)

                    # 使用噪声更新 current_sample
                    eta_star = (1 - alpha_tminus1) ** 0.5 / ((1 - (alpha_t / alpha_tminus1)) * ((1 - alpha_tminus1) / (1 - alpha_t))) ** 0.5
                    eta = eta_star * scale[s]
                    c1 = eta * ((1 - (alpha_t / alpha_tminus1)) * ((1 - alpha_tminus1) / (1 - alpha_t))) ** 0.5
                    c2 = max(0, ((1 - alpha_tminus1) - c1 ** 2) ** 0.5)
                    x_tminus1 = (alpha_tminus1 ** 0.5) * X0_t + c2 * predicted + c1 * noise

                    # 在 phased_flag 设置下，决定是否使用不同的更新方式
                    if phased_flag:
                        if t_minus1 > 25:
                            current_sample = x_tminus1
                        else:
                            current_sample = X0_t
                    else:
                        if t_minus1 > 0:
                            current_sample = x_tminus1
                        else:
                            current_sample = X0_t

            imputed_samples[:, i] = current_sample.detach()

        return imputed_samples

    def golden_noise_maker(self, observed_data, cond_mask, side_info,itp_info):
        """
        output:return plain_noise,golden_noise
        """
        # first we apply one DDPM step to get XT-1
        T = self.generator.num_steps - 1
        coeff1 = 1 / self.generator.alpha_hat[T]**0.5
        coeff2 = (1-self.generator.alpha_hat[T])/(1-self.generator.alpha_torch[T])**0.5
        plain_noise = torch.randn_like(observed_data)
        diff_input = ((1-cond_mask)*plain_noise).unsqueeze(1)
        predicted = self.generator.diffmodel(diff_input,torch.tensor(T).to(self.device), side_info, itp_info,cond_mask)  
        noise = torch.randn_like(observed_data)
        sigma = (
            (1.0 - self.generator.alpha_torch[T-1]) / (1.0 - self.generator.alpha_torch[T]) * self.generator.beta[T]
        ) ** 0.5
        x_T_minus1 = coeff1*(plain_noise-coeff2*predicted)+ sigma*noise
        # then we apply DDIM inversion to get so called golden noise
        coeff3 = (self.generator.alpha_torch[T]/self.generator.alpha_torch[T-1])**0.5
        coeff4 = (1-self.generator.alpha_torch[T])**0.5 - coeff3*(1-self.generator.alpha_torch[T-1])**0.5
        golden_noise = coeff3*x_T_minus1 + coeff4*predicted
        return plain_noise,golden_noise
    
    # def golden_noise_maker(self, observed_data, cond_mask, side_info,itp_info, inversion_step=1,plain_noise = None):
    #     """
    #     output:return plain_noise,golden_noise
    #     """
    #     # first we apply one DDPM step to get XT-1
    #     T = self.generator.num_steps - 1
    #     T_minus1 = T - inversion_step
    #     coeff1 = 1 / self.generator.alpha_hat[T]**0.5
    #     coeff2 = (1-self.generator.alpha_torch[T])**0.5
    #     #plain_noise = torch.randn_like(observed_data)
    #     diff_input = ((1-cond_mask)*plain_noise).unsqueeze(1)
    #     predicted = self.generator.diffmodel(diff_input,torch.tensor(T).to(self.device), side_info, itp_info,cond_mask)  
    #     noise = torch.randn_like(observed_data)
    #     sigma = (1-self.generator.alpha_torch[T_minus1])**0.5
    #     x_T_minus1 = coeff1*(plain_noise-coeff2*predicted)+ sigma*noise
    #     # then we apply DDIM inversion to get so called golden noise
    #     coeff3 = (self.generator.alpha_torch[T]/self.generator.alpha_torch[T_minus1])**0.5
    #     coeff4 = (1-self.generator.alpha_torch[T])**0.5 - coeff3*(1-self.generator.alpha_torch[T_minus1])**0.5
    #     golden_noise = coeff3*x_T_minus1 + coeff4*predicted
    #     return plain_noise,golden_noise
    
    def  DDIMimpute_with_golden_noise(self, observed_data, cond_mask, side_info, n_samples,itp_info,consis_flag,phased_flag,start_noise,observed_mask=None):
       
        DDIM_seq1 = self.list1
        DDIM_seq2 = DDIM_seq1[1:]
        DDIM_seq2.append(0)
        


        B, K, L = observed_data.shape

        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)


        for i in range(n_samples):
         
            #current_sample = torch.randn_like(observed_data)      
            #plain_noise,golden_noise = self.golden_noise_maker(observed_data,cond_mask,side_info,itp_info,inversion_step=10,plain_noise=current_sample)
           
            current_sample = start_noise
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
                    alpha_tminus1_low = self.generator.alpha_torch[tminus1_low_idx]
                    alpha_tminus1_high = self.generator.alpha_torch[tminus1_high_idx]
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
                    alpha_t_low = self.generator.alpha_torch[t_low_idx]
                    alpha_t_high = self.generator.alpha_torch[t_high_idx]
                    alpha_t = alpha_t_low + (alpha_t_high-alpha_t_low)*(t-t_low_idx)

                    tminus1_low_idx = torch.floor(t_minus1).long()
                    tminus1_high_idx = torch.ceil(t_minus1).long()
                    alpha_tminus1_low = self.generator.alpha_torch[tminus1_low_idx]
                    alpha_tminus1_high = self.generator.alpha_torch[tminus1_high_idx]
                    alpha_tminus1 = alpha_tminus1_low + (alpha_tminus1_high-alpha_tminus1_low)*(t_minus1-tminus1_low_idx)
                    
                
                
                    ### start here for xt-->x0-->xt-1
                    diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                    predicted = self.generator.diffmodel(diff_input,torch.tensor(t).to(self.device), side_info, itp_info,cond_mask)  
                    X0_t = (current_sample-predicted*((1-alpha_t)**0.5))/(alpha_t**0.5)

                  
                    eta_star = (1 - alpha_tminus1)**0.5/((1-(alpha_t/alpha_tminus1))*((1-alpha_tminus1)/(1-alpha_t)))**0.5
                    eta = eta_star*scale[s]
                    #eta = 1
                    c1 = (
                            eta * ((1-(alpha_t/alpha_tminus1))*((1-alpha_tminus1)/(1-alpha_t)))**0.5
                    )
                    c2 = max(0,((1 - alpha_tminus1) - c1**2)**0.5)
                    noise = torch.randn_like(current_sample)                     
                    x_tminus1 = (alpha_tminus1**0.5)*X0_t + c2*predicted + c1*noise
                    #x_tminus1 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c1*noise
                    #x_tminus1 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + (1-self.generator.alpha_torch[t_minus1])**0.5*noise
                    ### end here for x_t-1 has been acquired
                    
                    #really important
                    #current_sample = x_tminus1
                    if phased_flag:
                        if t_minus1 > 25:
                            current_sample = x_tminus1
                        # else:
                        #     c2 = ((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5
                        #     current_sample = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted
                        else :
                            current_sample = X0_t
                    else:
                        if t_minus1 > 0:
                            current_sample = x_tminus1
                        # else:
                        #     c2 = ((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5
                        #     current_sample = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted
                        else :
                            current_sample = X0_t     

            imputed_samples[:, i] = current_sample.detach()
        return imputed_samples
    

    def DDIMimpute_Heun(self, observed_data, cond_mask, side_info, n_samples,itp_info,consis_flag,phased_flag,observed_mask=None):
       
        print(1)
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
                    alpha_tminus1_low = self.generator.alpha_torch[tminus1_low_idx]
                    alpha_tminus1_high = self.generator.alpha_torch[tminus1_high_idx]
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
                    alpha_t_low = self.generator.alpha_torch[t_low_idx]
                    alpha_t_high = self.generator.alpha_torch[t_high_idx]
                    alpha_t = alpha_t_low + (alpha_t_high-alpha_t_low)*(t-t_low_idx)

                    tminus1_low_idx = torch.floor(t_minus1).long()
                    tminus1_high_idx = torch.ceil(t_minus1).long()
                    alpha_tminus1_low = self.generator.alpha_torch[tminus1_low_idx]
                    alpha_tminus1_high = self.generator.alpha_torch[tminus1_high_idx]
                    alpha_tminus1 = alpha_tminus1_low + (alpha_tminus1_high-alpha_tminus1_low)*(t_minus1-tminus1_low_idx)
                    
                
                
                    ### start here for xt-->x0-->xt-1
                    diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                    predicted = self.generator.diffmodel(diff_input,torch.tensor(t).to(self.device), side_info, itp_info,cond_mask)  
                    X0_t = (current_sample-predicted*((1-alpha_t)**0.5))/(alpha_t**0.5)

                    #### for Heun 2 ORDER
                    x_tminus1_partial = (alpha_tminus1**0.5)*X0_t + (1-alpha_tminus1)**0.5*predicted
                    diff_input_partial  = ((1-cond_mask)*x_tminus1_partial).unsqueeze(1) #(B,1,K,L)
                    predicted_partial = self.generator.diffmodel(diff_input_partial,torch.tensor(t_minus1).to(self.device), side_info, itp_info,cond_mask)
                    #predicted_true = 0.5*(predicted_partial+predicted)
                    predicted_true = predicted_partial
                    X0_t = (x_tminus1_partial-predicted_partial*((1-alpha_tminus1)**0.5))/(alpha_tminus1**0.5)

   

                   

                   
                    eta_star = (1 - alpha_tminus1)**0.5/((1-(alpha_t/alpha_tminus1))*((1-alpha_tminus1)/(1-alpha_t)))**0.5
                    eta = eta_star*scale[s]
                    #eta = 1
                    c1 = (
                            eta * ((1-(alpha_t/alpha_tminus1))*((1-alpha_tminus1)/(1-alpha_t)))**0.5
                    )
                    c2 = max(0,((1 - alpha_tminus1) - c1**2)**0.5)
                    noise = torch.randn_like(current_sample)
                    x_tminus1 = (alpha_tminus1**0.5)*X0_t + c2*predicted_true + c1*noise
                    #x_tminus1 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c1*noise
                    #x_tminus1 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + (1-self.generator.alpha_torch[t_minus1])**0.5*noise
                    ### end here for x_t-1 has been acquired
                    
                    #really important
                    #current_sample = x_tminus1
                    if phased_flag:
                        if t_minus1 > 25:
                            current_sample = x_tminus1
                        # else:
                        #     c2 = ((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5
                        #     current_sample = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted
                        else :
                            current_sample = X0_t
                    else:
                        if t_minus1 > 0:
                            current_sample = x_tminus1
                        # else:
                        #     c2 = ((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5
                        #     current_sample = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted
                        else :
                            current_sample = X0_t

    
            imputed_samples[:, i] = current_sample.detach()
        return imputed_samples
    
    def  DDIMimpute_multi_path(self, observed_data, cond_mask, side_info, n_samples,itp_info,eta,observed_mask=None):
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


        for i in range(n_samples//2):
         
            current_sample = torch.randn_like(observed_data)      
            #current_sample = noise_a  
            scale = [1 for i in range(1000)] 
            #scale = [0 for i in range(1000)]
            for s in range(0,len(DDIM_seq1)):
                t = DDIM_seq1[s]
                t_minus1 = DDIM_seq2[s]
                
                # if s == 0 :
                #     print("cond_mask:",cond_mask)
                #     print("observed_data:",observed_data)
                #     print("xT:",current_sample)
                #     print("模型预测噪声:",predicted)
                #     print("coeff1_t:",1/(self.generator.alpha_torch[t]**0.5) )
                #     print("coeff2_t:",((1-self.generator.alpha_torch[t])**0.5)/(self.generator.alpha_torch[t]**0.5) )
                #     X0_t = (current_sample-predicted*((1-self.generator.alpha_torch[t])**0.5))/(self.generator.alpha_torch[t]**0.5) 
                #     print("第一步x_0T:",X0_t)
                #     c = (1 - self.generator.alpha_torch[t_minus1])**0.5
                #     noise = torch.randn_like(current_sample)
                #     x_tminus1 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c*noise
                #     x_tminus1_eta0 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t  + c*predicted
                #     eval_mask = observed_mask-cond_mask
                #     # print(f"第{t_minus1}步随机:",((x_tminus1-observed_data)**2*eval_mask).sum()/eval_mask.sum())
                #     # print(f"第{t_minus1}步确定:",((x_tminus1_eta0-observed_data)**2*eval_mask).sum()/eval_mask.sum())
                #     # print(f"第{t_minus1}步随机:",((x_tminus1-observed_data)**2*eval_mask))
                #     # print(f"第{t_minus1}步确定:",((x_tminus1_eta0-observed_data)**2*eval_mask))
                #     matrix = ((x_tminus1-observed_data)**2-(x_tminus1_eta0-observed_data)**2)*eval_mask
                #     print(f"第{t_minus1}步随机-确定:",(((x_tminus1-observed_data)**2-(x_tminus1_eta0-observed_data)**2)*eval_mask))
                #     print("正数个数:",torch.sum(matrix>0))
                #     print("负数个数:",torch.sum(matrix<0))
                #     print("eval个数：",eval_mask.sum())
                #     diff_input_eta1 = ((1-cond_mask)*x_tminus1).unsqueeze(1) #(B,1,K,L)
                #     predicted_eta1 = self.generator.diffmodel(diff_input_eta1,torch.tensor(t_minus1).to(self.device), side_info, itp_info,cond_mask)
                #     x0_tminus1_eta1 = (x_tminus1- (1 - self.generator.alpha_torch[t_minus1])**0.5*predicted_eta1)/(self.generator.alpha_torch[t_minus1]**0.5)

                #     diff_input_eta0 = ((1-cond_mask)*x_tminus1_eta0).unsqueeze(1) #(B,1,K,L)
                #     predicted_eta0 = self.generator.diffmodel(diff_input_eta0, torch.tensor(t_minus1).to(self.device), side_info,itp_info,cond_mask)
                #     x0_tminus1_eta0 = (x_tminus1- (1 - self.generator.alpha_torch[t_minus1])**0.5*predicted_eta0)/(self.generator.alpha_torch[t_minus1]**0.5)

                #     print(((x0_tminus1_eta1-observed_data)**2-(x0_tminus1_eta0-observed_data)**2)*eval_mask)
              
                ### start here for xt-->x0-->xt-1
                diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                predicted = self.generator.diffmodel(diff_input,torch.tensor(t).to(self.device), side_info, itp_info,cond_mask)  
                X0_t = (current_sample-predicted*((1-self.generator.alpha_torch[t])**0.5))/(self.generator.alpha_torch[t]**0.5)
                #X0_t = self.x0_predictor_midpoint(current_sample,side_info,t,itp_info,cond_mask)
                # X0_t = self.second_order_predictor(current_sample,side_info,t,itp_info,cond_mask)
                #X0_t = self.x0_predictor_trapezoidal(current_sample,side_info,t,itp_info,cond_mask,h=3)
                #X0_t = self.x0_predictor_rk4(current_sample,side_info,t,itp_info,cond_mask,h=2)
                
                ### here we get x0 from xt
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
                #x_tminus1 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c1*noise
                #x_tminus1 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + (1-self.generator.alpha_torch[t_minus1])**0.5*noise
                ### end here for x_t-1 has been acquired
                
                #really important
                #current_sample = x_tminus1
                if t_minus1 > 25:
                    current_sample = x_tminus1
                # else:
                #     c2 = ((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5
                #     current_sample = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted
                else :
                    current_sample = X0_t
            imputed_samples[:, i] = current_sample.detach()
        DDIM_seq1 = self.list2
        DDIM_seq2 = DDIM_seq1[1:]
        DDIM_seq2.append(0)
        for i in range(n_samples//2,n_samples):     
            current_sample = torch.randn_like(observed_data)      
            #current_sample = noise_a  
            scale = [1 for i in range(1000)] 
            #scale = [0 for i in range(1000)]
            for s in range(0,len(DDIM_seq1)):
                t = DDIM_seq1[s]
                t_minus1 = DDIM_seq2[s]
                
            
                ### start here for xt-->x0-->xt-1
                diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                predicted = self.generator.diffmodel(diff_input, torch.tensor(t).to(self.device), side_info,itp_info,cond_mask)  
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
        
                if t_minus1 > 25:
                    current_sample = x_tminus1
    
                else :
                    current_sample = X0_t
            imputed_samples[:, i] = current_sample.detach()
        return imputed_samples
    
    # one step epsilon(专门训练) MAE 14.25(10 samples)
    # one step epsilon(非专门训练) MAE 20.37(10 samples)
    # one step x0(非专门训练) MAE 10.52(10 samples)
    def one_step_impute_epsilon(self,observed_data,cond_mask,side_info,n_samples,itp_info):
        B,K,L = observed_data.shape

        imputed_samples = torch.zeros(B,n_samples,K,L)
        
        for i in range(n_samples):
            current_sample = torch.randn_like(observed_data)
            T = self.generator.num_steps - 1
            diff_input = ((1 - cond_mask) * current_sample).unsqueeze(1)  # (B,1,K,L)
            predicted_epsilon = self.generator.diffmodel(diff_input,torch.tensor([T]).to(self.device),side_info,itp_info,cond_mask)
            coeff1_T = 1/(self.generator.alpha_torch[T])**0.5
            coeff2_T = (1-self.generator.alpha_torch[T])**0.5
            x0_t_epsilon = coeff1_T*(current_sample-coeff2_T*predicted_epsilon)
            current_sample = x0_t_epsilon
            imputed_samples[:,i] = current_sample.detach()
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
        for t in range(0,100):
            # sigma = (
            #                 (1.0 - self.generator.alpha[t - 1]) / (1.0 - self.generator.alpha[t]) * self.generator.beta[t]
            #             ) ** 0.5
            # coeff = (self.generator.beta[t]**2)/(2*sigma**2*self.generator.alpha_hat[t]*(1-self.generator.alpha_torch[t]))
            coeff1 = self.generator.alpha_torch[t]**0.5
            coeff2 = (1-self.generator.alpha_torch[t])**0.5
            # coeff1 = 1/self.generator.alpha_torch[t]**0.5
            # coeff2 = (1-self.generator.alpha_torch[t])**0.5/self.generator.alpha_torch[t]**0.5
            print(f"{t}:{coeff1},{coeff2}")
            SNR = coeff1**2/coeff2**2
            print(f"the signal-to-noise ratio of {t}:{SNR}")

    def test_for_general_consistency(self,t,diff_input_t,observed_data,side_info,itp_info,cond_mask,observed_mask,x_t):
        scaler = torch.from_numpy(self.train_std).to(self.device).float()
        eval_mask = observed_mask-cond_mask
        num_eval = eval_mask.sum()
        epsilon0_t = self.generator.diffmodel(diff_input_t,torch.tensor([t]).to(self.device),side_info,itp_info,cond_mask)
        

        coeff1_t = 1/(self.generator.alpha_torch[t])**0.5
        coeff2_t = (1-self.generator.alpha_torch[t])**0.5
        x0_t = coeff1_t*(x_t-coeff2_t*epsilon0_t)

        
  
        #x0_t_loss = (x0_t-observed_data)**2*eval_mask


        # consistency_loss = (x0_t-x0_tminus1)**2*eval_mask*(scaler**2)
        x0_t_loss = (x0_t-observed_data)**2*eval_mask*(scaler**2)
        # x0_tminus1_loss = (x0_tminus1-observed_data)**2*eval_mask*(scaler**2)

        # consistency_loss = torch.abs(x0_t-x0_tminus1)*eval_mask*(scaler)
        # x0_t_loss = torch.abs(x0_t-observed_data)*eval_mask*(scaler)
        # x0_tminus1_loss = torch.abs(x0_tminus1-observed_data)*eval_mask*(scaler)
        print(f"t={t},x0t误差",x0_t_loss.sum()/(num_eval if num_eval>0 else 1))
        return 0
   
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
    
    def impute_skip(self, observed_data, cond_mask, side_info, n_samples, itp_info):
        B, K, L = observed_data.shape

        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)
        DDPM_seq1 = self.list1
        DDPM_seq2 = DDPM_seq1[1:]
        DDPM_seq2.append(0)

        for i in range(n_samples):
            

            current_sample = torch.randn_like(observed_data)

            for s in range(len(DDPM_seq1)):
                t = DDPM_seq1[s]
                t_minus1 = DDPM_seq2[s]
                diff_input = ((1 - cond_mask) * current_sample).unsqueeze(1)  # (B,1,K,L)
                predicted = self.generator.diffmodel(diff_input,torch.tensor([t]).to(self.device), side_info,  itp_info, cond_mask)

                coeff1 = 1 / self.generator.alpha_hat[t] ** 0.5
                coeff2 = (1 - self.generator.alpha_hat[t]) / (1 - self.generator.alpha[t]) ** 0.5
                current_sample = coeff1 * (current_sample - coeff2 * predicted)

                if t > 0:
                    noise = torch.randn_like(current_sample)
                    sigma = (
                        (1.0 - self.generator.alpha[t_minus1]) / (1.0 - self.generator.alpha[t]) * self.generator.beta[t]
                    ) ** 0.5
                    current_sample += sigma * noise

            imputed_samples[:, i] = current_sample.detach()
        return imputed_samples
    

    #   # 定义二阶 Heun's 方法
    # def heun_second_order(self, x_t, t, delta_t, cond_mask, side_info, itp_info):
        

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
    #     xt_1 = nu(x_t, et_1, t, t + delta_t)
    #     et_2 = f(xt_1, t + delta_t)

    #     et_true = 0.5 * (et_1 + et_2)  # 二阶 Heun's 方法的平均值
    #     x_prev = nu(x_t, et_true, t, t + delta_t)

    #     return x_prev, et_true

    # # 二阶线性多步方法
    # def linear_multistep_second_order(self, x_t, t, delta_t, cond_mask, side_info, itp_info, gradients):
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
    #         x_prev = nu(x_t, e_t_true, t, max(0,t + delta_t))
    #     else:
    #         print("Error! No enough gradients for PLMS2")

    #     gradients.append(e_t_true)
    #     if len(gradients) > 1:
    #         gradients.pop(0)
    #     return x_prev

    # # 主采样函数更新
    # def FastSTI_Sampling_order2(self, observed_data, cond_mask, side_info, n_samples, itp_info):
    #     T = 100
    
    #     B, K, L = observed_data.shape
    #     #delta_t_list = [-1,-16,-10,-9,-11,-2]
    #     #delta_t_list = [-7,-14,-6,-3,-17,-2]
    #     #delta_t_list = [-24,-25]
    #     imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)

    #     for i in range(n_samples):
    #         t = T - 1
    #         x_T = torch.randn_like(observed_data)
    #         x_t = x_T
    #         gradients = []  
    #         cnt = 0

    #         #while t > 0 and cnt<12:
    #         while t > 0:
    #             #print(t)
    #             delta_t = -1
    #             #delta_t = delta_t_list[cnt]
    #             if cnt == 0:
                    
    #                 x_t, e_t = self.heun_second_order(x_t, t,delta_t, cond_mask, side_info, itp_info)
    #                 gradients.append(e_t)
    #                 t = t + delta_t
    #             else:
                    
    #                 x_t = self.linear_multistep_second_order(x_t, t,delta_t, cond_mask, side_info, itp_info, gradients)
    #                 t = t + delta_t
    #             cnt += 1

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
        T = 100
    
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

            while t > 0 :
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
    
    
    def x0_predictor(self,x_t,side_info,t,itp_info,cond_mask):
        ########################## one-order 
        # diff_input = ((1-cond_mask)*x_t).unsqueeze(1) #(B,1,K,L)
        # predicted = self.generator.diffmodel(diff_input,torch.tensor(t).to(self.device), side_info, itp_info,cond_mask)  
        # X0_t = (x_t-predicted*((1-self.generator.alpha_torch[t])**0.5))/(self.generator.alpha_torch[t]**0.5)
        # return X0_t
        ##########################
        ########################## 2-order
        diff_input = ((1-cond_mask)*x_t).unsqueeze(1) #(B,1,K,L)
        et_1 = self.generator.diffmodel(diff_input,torch.tensor(t).to(self.device),side_info,itp_info,cond_mask)
        def nu(x, e_t, t, t_minus1):
            alpha_t = self.generator.alpha_torch[t]
            alpha_t_minus1 = self.generator.alpha_torch[t_minus1]
            res = (alpha_t_minus1**0.5 / alpha_t**0.5) * x - ((alpha_t_minus1 - alpha_t) /
                    (alpha_t**0.5 * (((1 - alpha_t_minus1) * alpha_t)**0.5 + ((1 - alpha_t) * alpha_t_minus1)**0.5))) * e_t
            return res
        x0_halft = nu(x_t,et_1,t,int(t/2))

        # x0_t_1 = (x_t-et_1*((1-self.generator.alpha_torch[t])**0.5))/(self.generator.alpha_torch[t]**0.5)
        # noise = torch.randn_like(x_t)
        # x0_halft = self.generator.alpha_torch[int(t/2)]**0.5*x0_t_1 + (1.0-self.generator.alpha_torch[int(t/2)])**0.5*et_1
        diff_input_halft = ((1-cond_mask)*x0_halft).unsqueeze(1) #(B,1,K,L)
        et_2 = self.generator.diffmodel(diff_input_halft,torch.tensor(int(t/2)).to(self.device),side_info,itp_info,cond_mask)
        x0_t_2 = (x0_halft-et_2*((1-self.generator.alpha_torch[int(t/2)])**0.5))/(self.generator.alpha_torch[int(t/2)]**0.5)
        return x0_t_2
        
    def x0_predictor_trapezoidal(self, x_t, side_info, t, itp_info, cond_mask, h=1):
        # 当前步的噪声估计
        diff_input = ((1 - cond_mask) * x_t).unsqueeze(1)  # (B, 1, K, L)
        predicted_t = self.generator.diffmodel(
            diff_input,torch.tensor(t).to(self.device), side_info,  itp_info, cond_mask
        )  # 当前时刻 t 的噪声估计

        # 前一时间步 t-h 的噪声估计
        t_prev = t - h
        diff_input_prev = ((1 - cond_mask) * x_t).unsqueeze(1)  # (B, 1, K, L)
        predicted_t_prev = self.generator.diffmodel(
            diff_input_prev,torch.tensor(t_prev).to(self.device), side_info,  itp_info, cond_mask
        )

        # 梯形法修正公式
        alpha_t = self.generator.alpha_torch[t]
        alpha_t_prev = self.generator.alpha_torch[t_prev]
        X0_t = (x_t - ((predicted_t * ((1 - alpha_t) ** 0.5) + predicted_t_prev * ((1 - alpha_t_prev) ** 0.5)) / 2)) / ((alpha_t ** 0.5 + alpha_t_prev ** 0.5) / 2)
        return X0_t
    
    def x0_predictor_rk4(self, x_t, side_info, t, itp_info, cond_mask, h=1):
        # 定义导函数 f(x, t)
        def f(x, t):
            diff_input = ((1 - cond_mask) * x).unsqueeze(1)  # (B, 1, K, L)
            predicted = self.generator.diffmodel(
                diff_input,torch.tensor(t).to(self.device), side_info,  itp_info, cond_mask
            )
            return predicted * ((1 - self.generator.alpha_torch[t]) ** 0.5)

        # 计算 k1, k2, k3, k4
        k1 = f(x_t, t)
        k2 = f(x_t - h / 2 * k1, int(t - h / 2))
        k3 = f(x_t - h / 2 * k2, int(t - h / 2))
        k4 = f(x_t - h * k3, t - h)

        # 四阶龙格-库塔公式
        alpha_t = self.generator.alpha_torch[t]
        X0_t = (x_t - h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)) / (alpha_t ** 0.5)
        return X0_t

    def x0_predictor_two_step(self, x_t, side_info, t, itp_info, cond_mask):
    # 当前步的噪声估计 f(t, x_t)
        diff_input = ((1 - cond_mask) * x_t).unsqueeze(1)  # (B, 1, K, L)
        predicted_t = self.generator.diffmodel(
            diff_input,torch.tensor(t).to(self.device), side_info,  itp_info, cond_mask
        )  # f(t, x_t)

        # 欧拉法预测 x0_predict
        alpha_t = self.generator.alpha_torch[t]
        x0_predict = (x_t - ((1 - alpha_t) ** 0.5) * predicted_t) / (alpha_t ** 0.5)

        # 计算 t=0 的噪声估计 f(0, x0_predict)
        diff_input_0 = ((1 - cond_mask) * x0_predict).unsqueeze(1)  # (B, 1, K, L)
        predicted_0 = self.generator.diffmodel(
            diff_input_0,torch.tensor(0).to(self.device), side_info,  itp_info, cond_mask
        )  # f(0, x0_predict)

        # 梯形法修正 x0
        X0_t = x_t - (t / 2) * (
            ((1 - alpha_t) ** 0.5) * predicted_t + ((1 - self.generator.alpha_torch[0]) ** 0.5) * predicted_0
        )

        return X0_t
    
    def x0_predictor_midpoint(self, x_t, side_info, t, itp_info, cond_mask):
    # 当前步的噪声估计 f(t, x_t)
        diff_input = ((1 - cond_mask) * x_t).unsqueeze(1)  # (B, 1, K, L)
        predicted_t = self.generator.diffmodel(
            diff_input,torch.tensor(t).to(self.device), side_info,  itp_info, cond_mask
        )  # f(t, x_t)
        coeff = self.generator.alpha_torch[t]/self.generator.alpha_torch[int(t/2)]
        x_midpoint = (x_t- (1-coeff)**0.5*predicted_t)/(coeff**0.5)

    
        diff_input_midpoint = ((1 - cond_mask) * x_midpoint).unsqueeze(1)  # (B, 1, K, L)
        predicted_midpoint = self.generator.diffmodel(
            diff_input_midpoint,torch.tensor(0).to(self.device), side_info,  itp_info, cond_mask
        )  # f(0, x0_predict)

        X0_t = (x_midpoint-(1-self.generator.alpha_torch[int(t/2)])**0.5*predicted_midpoint)/(self.generator.alpha_torch[int(t/2)]**0.5)
        return X0_t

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
            res = (alpha_t_minus1**0.5/alpha_t**0.5)*x_t-((alpha_t_minus1-alpha_t)/(alpha_t**0.5*(((1-alpha_t_minus1)*alpha_t)**0.5+((1-alpha_t)*alpha_t_minus1)**0.5 )))*e_t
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
        print(x_prev)
    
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
            res = (alpha_t_minus1**0.5/alpha_t**0.5)*x_t-((alpha_t_minus1-alpha_t)/(alpha_t**0.5*(((1-alpha_t_minus1)*alpha_t)**0.5+((1-alpha_t)*alpha_t_minus1)**0.5 )))*e_t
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
        T = 100  # 总采样步数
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
                steps=7,  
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

    def plot_and_save_graph(self,coeffs, final_sample, mae_current, save_path, b_idx, k_idx):
        """
        绘制 coeffs 和 final_sample 的绝对值之差，并将 mae_current 也画出来。 
        仅在 mae_current 不为 0 时绘制 coeffs 和 final_sample 之间的绝对值之差。
        
        :param coeffs: 形状为 (B, K, L)
        :param final_sample: 形状为 (B, L, K)
        :param mae_current: 形状为 (B, L, K)
        :param save_path: 保存路径
        :param b_idx: 批次索引
        :param k_idx: 特征索引
        """
        
        # 提取当前 batch 和特征的值
        coeffs_data = coeffs[b_idx, k_idx, :].cpu().numpy()
        final_sample_data = final_sample[b_idx, :, k_idx].cpu().numpy()
        mae_data = mae_current[b_idx, :, k_idx].cpu().numpy()

        # 计算 coeffs 和 final_sample 的绝对值之差
        abs_diff = abs(coeffs_data - final_sample_data)

        # 创建一个掩码，忽略 mae 为 0 的位置
        mask = mae_data != 0
        abs_diff_masked = abs_diff * mask

        # 设置绘图
        plt.figure(figsize=(10, 6))

        # 画 coeffs
        #plt.plot(coeffs_data, label="coeffs", color='blue', linestyle='-', marker='o')

        # 画 final_sample
        #plt.plot(final_sample_data, label="final_sample", color='red', linestyle='-', marker='x')

        # 画 mae_current
        plt.plot(mae_data, label="MAE", color='green', linestyle='--', marker='s')

        # 画 abs_diff 仅在 mae_current 不为0 的位置
        plt.plot(abs_diff_masked, label="abs_diff (non-zero MAE)", color='purple', linestyle='-', marker='.')

        # 添加标题和标签
        plt.title(f"Comparison for B={b_idx}, K={k_idx}")
        plt.xlabel("Time Steps (L)")
        plt.ylabel("Value")
        plt.legend(loc='best')
        
        # 保存图像
        plt.tight_layout()
        plt.savefig(f"{save_path}/B{b_idx}_K{k_idx}_comparison.png")
        plt.close()

def mean_itp(ob_data, cond_mask):

    
    print(ob_data.shape)
    B, L, K = ob_data.size()  
    itp_res = torch.zeros_like(ob_data)  
    
    for i in range(B):  
        tmp_data = ob_data[i, :, :].float()  
        

        masked_data = tmp_data.where(cond_mask[i, :, :] == 1, torch.nan)
        

        means = torch.nanmean(masked_data, dim=0)
        

        itp_data = tmp_data.where(cond_mask[i, :, :] == 1, means)
        

        itp_res[i, :, :] = itp_data
    
    itp_res = torch.where(torch.isnan(itp_res), torch.tensor(0.0).to(itp_res.device), itp_res)
    
    return itp_res