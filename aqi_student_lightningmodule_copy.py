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
from aqi_student_lightningmodule import AqiStudentLightningModule

def compute_loss(label_data, imputed_results, eval_mask,theta=0.5, alpha=0.3):
        abs_errors = torch.abs(label_data - imputed_results)* eval_mask
      
        # 定义你关心的百分位（0到1之间）
        q = torch.tensor([0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).to(abs_errors.device)

        # 计算百分位数
        quantiles = torch.quantile(abs_errors[abs_errors!=0], q)

        print(f"P25: {quantiles[0]:.4f}, 中位数: {quantiles[1]:.4f}, P75: {quantiles[2]:.4f}")
        print(f"P90: {quantiles[3]:.4f}, P95: {quantiles[4]:.4f}, P99: {quantiles[5]:.4f}")

        # 创建超过阈值的掩码
        threshold_mask = (abs_errors > theta).float()

        # 调整误差：对超过阈值的部分应用放大因子
        adjusted_errors = abs_errors * (1 + (alpha - 1) * threshold_mask)
        return adjusted_errors.sum() / eval_mask.sum()

import torch

def compute_dynamic_huber_loss(label_data, imputed_results, eval_mask):
    """
    动态 Huber Loss：
    自动计算当前 Batch 有效误差的 P75 作为阈值 theta。
    """
    
    # 1. 计算基础绝对误差
    abs_errors = torch.abs(label_data - imputed_results) * eval_mask
    
    # 2. 提取有效误差（用于统计 P75）
    # 使用 eval_mask > 0 提取所有需要评估的点
    valid_errors = abs_errors[eval_mask > 0]
    
    # --- 安全检查：防止该 Batch 全是缺失值 ---
    if valid_errors.numel() == 0:
        return torch.tensor(0.0, device=abs_errors.device, requires_grad=True)
    
    # 3. 动态计算 theta (P75)
    # .detach() 是必须的！我们不希望优化器去优化 theta 本身
    theta = torch.quantile(valid_errors, 0.6).detach()

    # (可选) 打印调试信息，观察 theta 的变化趋势
    # print(f"Current Batch Dynamic Theta (P75): {theta.item():.4f}")

    # 4. Huber Loss 计算逻辑 (使用 torch.where 更简洁)
    # 如果 error <= theta: 0.5 * error^2
    # 如果 error > theta:  theta * (error - 0.5 * theta)
    loss_matrix = torch.where(
        abs_errors <= theta,
        0.5 * (abs_errors ** 2),             # MSE 区间
        theta * (abs_errors - 0.5 * theta)   # MAE 区间
    )
    
    # 5. 只对 mask 内的部分求平均
    return loss_matrix.sum() / (eval_mask.sum() + 1e-8)


class AqiStudentLightningModule1(pl.LightningModule):
    def __init__(self,config,device,target_dim=36,seq_len=36,alpha_1=1,alpha_2=1,epoch=100,lr=0.001,is_initialized=True):
        super().__init__()
        path = "/home/duanlei/121//AccPriSTI/data/pm25/pm25_meanstd.pk"
        with open(path, "rb") as f:
            self.train_mean, self.train_std = pickle.load(f)
        self.lr = lr
        self.epoch = epoch
        checkpoint_path = "/home/duanlei/121/AccPriSTI/experiments/parameter_study/aqi_pristi/7vs3/last.ckpt"
        alm = AqiStudentLightningModule.load_from_checkpoint(checkpoint_path,config=config,device=self.device,target_dim=36,seq_len=36,alpha_gt=1,alpha_kd=1)
        self.teacher = alm.student
        self.student = PriSTI_aqi36(config,device,target_dim,seq_len)
        self.student.load_state_dict(torch.load("/home/duanlei/121/AccPriSTI/save/aqi36/model.pth"))
        self.freeze_teacher()

        self.step_counter = 0 
        self.alpha_1 = alpha_1
        self.alpha_2 = alpha_2

        self.total_steps = 329*200
        self.initial_alpha_gt = 0.05
        self.final_alpha_gt = 0.1
    
    def freeze_teacher(self):
        """冻结教师模型的所有参数"""
        for param in self.teacher.parameters():
            param.requires_grad = False

    def on_epoch_start(self):
        self.step_counter = 0  

    def training_step(self,batch,batch_idx):

        # current_step = self.global_step
        # progress = np.clip(current_step / self.total_steps, 0, 1)
        # self.alpha_gt = (1 - progress) * self.initial_alpha_gt + progress * self.final_alpha_gt
        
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
        ) = self.student.process_data(batch)

        side_info = self.student.get_side_info(observed_tp, cond_mask)
        itp_info = coeffs.unsqueeze(1)
        eval_mask = observed_mask - cond_mask
        num_eval = eval_mask.sum()
        x_T = torch.randn_like(observed_data)
        diff_input = ((1-cond_mask)*x_T).unsqueeze(1)
        predicted = self.student.diffmodel(diff_input,torch.tensor([self.student.num_steps-1]).to(self.device),side_info,itp_info,cond_mask)
        predicted_x0 = x_T - predicted
        
        itp_info_for_teacher = (predicted_x0*(1-cond_mask) + observed_data*cond_mask).unsqueeze(1).to(self.device)
        teacher_predicted = self.teacher.diffmodel(diff_input,torch.tensor([self.teacher.num_steps-1]).to(self.device),side_info,itp_info_for_teacher,cond_mask)
        teacher_sample = x_T - teacher_predicted
        loss1 = ((torch.abs(predicted_x0-observed_data))*eval_mask).sum()/num_eval
        loss2 = ((torch.abs(observed_data-teacher_sample))*eval_mask).sum()/num_eval
        #loss = self.alpha_gt*loss_gt + self.alpha_kd*loss_kd
        loss = self.alpha_1*loss1 + self.alpha_2*loss2
        self.log("train_loss",loss,prog_bar=True,on_epoch=True)
        self.step_counter += 1
        return loss

        
 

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
    #         rank_of_cond_mask
    #     ) = self.student.process_data(batch)
        
    #     side_info = self.student.get_side_info(observed_tp, cond_mask)
    #     itp_info = coeffs.unsqueeze(1)
    #     eval_mask = observed_mask - cond_mask
    #     num_eval = eval_mask.sum()
    #     x_T = torch.randn_like(observed_data)
    #     diff_input = ((1-cond_mask)*x_T).unsqueeze(1)
    #     preself.pool_layers = nn.ModuleList
    #     loss_kd = 0
    #     loss_gt = 0
    #     if self.alpha_kd != 0:
    #         teacher_samples = self.DDIMimpute(observed_data, cond_mask,  side_info, 5, itp_info,consis_flag=1,phased_flag=1,observed_mask=observed_mask)
    #         samples_median = teacher_samples.median(dim=1).values
    #         teacher_sample = samples_median
    #         loss_kd = ((torch.abs(predicted_x0-teacher_sample)**2)*eval_mask).sum()/num_eval
    #     if self.alpha_gt != 0:
    #         loss_gt = ((torch.abs(predicted_x0-observed_data)**2)*eval_mask).sum()/num_eval
    #     loss = self.alpha_gt*loss_gt + self.alpha_kd*loss_kd
    #     self.log("train_loss",loss)
    #     print("train_loss:",loss)
    #     return loss
     
    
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
            rank_of_cond_mask
        ) = self.student.process_data(batch)
        side_info = self.student.get_side_info(observed_tp, cond_mask)
        itp_info = coeffs.unsqueeze(1)
        eval_mask = observed_mask - cond_mask
        num_eval = eval_mask.sum()
        x_T = torch.randn_like(observed_data)
        diff_input = ((1-cond_mask)*x_T).unsqueeze(1)
        #predicted_x0 = self.student.diffmodel(diff_input,torch.tensor([self.student.num_steps-1]).to(self.device),side_info,itp_info,cond_mask)
        predicted = self.student.diffmodel(diff_input,torch.tensor([self.student.num_steps-1]).to(self.device),side_info,itp_info,cond_mask)
        predicted_x0 = x_T - predicted
        loss = (torch.abs(predicted_x0-observed_data)**2*eval_mask).sum().item()/num_eval
        self.log("val_loss",loss,prog_bar=True,on_epoch=True)
        return loss
    
    def on_test_start(self):
        self.cnt = 0
        self.total_mae = 0
        self.total_mse = 0
        self.total_mre = 0
        self.evalpoints_total = 0
        self.total_time = 0
        self.test_start_time = time.time()  # 记录测试开始时间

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
        ) = self.student.process_data(batch)

        with torch.no_grad():
            cond_mask = gt_mask
            target_mask = observed_mask - cond_mask
            side_info = self.student.get_side_info(observed_tp, cond_mask)
            itp_info = coeffs.unsqueeze(1)
            #itp_info = observed_data.unsqueeze(1) + 0.2*torch.randn_like(observed_data).unsqueeze(1)
            B,K,L = cond_mask.size()

            # sample_num = 1  
            # imputed_samples = torch.zeros(B, sample_num, K, L).to(self.device)
            
            # for i in range(sample_num):
                  
            #     #############################################################
            #     teacher_step = 5
            #     diff_input = ((1-cond_mask)*sample).unsqueeze(1)
            #     epsilon = self.teacher.diffmodel(diff_input,torch.tensor(teacher_step).to(self.device),side_info,itp_info,cond_mask)
            #     sample = (sample-torch.sqrt(1-self.teacher.alpha_torch[teacher_step])*epsilon)/torch.sqrt(self.teacher.alpha_torch[teacher_step])
            #     #############################################################
            #imputed_samples = self.DDIMimpute(observed_data,cond_mask,side_info,n_samples=10,itp_info=itp_info,consis_flag=1,phased_flag=1)

            #       imputed_samples[:,i] = sample.detach()
            # sample = imputed_samples.median(dim=1).values
            x_T = torch.randn_like(observed_data)
            diff_input = ((1-cond_mask)*x_T).unsqueeze(1)
            t1 = time.time()
            predicted = self.student.diffmodel(diff_input,torch.tensor([self.student.num_steps-1]).to(self.device),side_info,itp_info,cond_mask)
            sample = x_T - predicted
            
            #sample = self.student.diffmodel(diff_input,torch.tensor([self.student.num_steps-1]).to(self.device),side_info,itp_info,cond_mask)
            t2 = time.time()
            print("time:",t2-t1)

            
            for i in range(len(cut_length)):  # to avoid double evaluation
                target_mask[i, ..., 0 : cut_length[i].item()] = 0

            final_sample = sample.permute(0,2,1).to(self.device) #(B,L,K)
            c_target = observed_data.permute(0,2,1)
            eval_points = target_mask.permute(0,2,1)
            observed_points = observed_mask.permute(0,2,1)
            
            for i in range(len(cut_length)):  # to avoid double evaluation
                    eval_points[i, ..., 0 : cut_length[i].item()] = 0


            self.test_end_time = time.time()  # 记录测试结束时间
            self.test_duration = self.test_end_time - self.test_start_time  # 计算耗时

         
            mae_current = (
                torch.abs((final_sample-c_target)*eval_points)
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
          
            self.cnt += 1  # 增加计数器以确保每个batch有唯一的文件名
        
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
    
    
    # def configure_optimizers(self):
    #     # 定义优化器
    #     optimizer_S = torch.optim.AdamW(
    #         self.student.parameters(), 
    #         lr=self.lr, 
    #         betas=(0.9, 0.999),
    #         #weight_decay=0.001
    #     ) 
    #     #optimizer_S = torch.optim.Adam(w)
    #     # 定义学习率线性衰减的 lambda 函数
    #     lr_lambda = lambda epoch: 1 - epoch / self.epoch
    #     # 创建学习率调度器
    #     #scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer_S, lr_lambda)
    #     scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_S, T_max=self.epoch)
    #     #scheduler = torch.optim.lr_scheduler.StepLR(optimizer_S, step_size=self.epoch/10, gamma=0.5)
    #     # 返回优化器和调度器
    #     return {
    #         'optimizer': optimizer_S,
    #         'lr_scheduler': {
    #             'scheduler': scheduler,
    #             'interval': 'epoch'
    #         }
    #     }

    def configure_optimizers(self):
        # 定义优化器
        optimizer_S = torch.optim.AdamW(
            self.student.parameters(), 
            lr=self.lr, 
            betas=(0.9, 0.999),
            #weight_decay=0.001
        ) 
        #optimizer_S = torch.optim.Adam(w)
        # 定义学习率线性衰减的 lambda 函数
        lr_lambda = lambda epoch: 1 - epoch / self.epoch
        # 创建学习率调度器
        #scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer_S, lr_lambda)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_S, T_max=329*30*28)
        #scheduler = torch.optim.lr_scheduler.StepLR(optimizer_S, step_size=self.epoch/10, gamma=0.5)
        # 返回优化器和调度器
        return {
            'optimizer': optimizer_S,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'step'
            }
        }
    
    def DDIMimpute(self, observed_data, cond_mask, side_info, n_samples,itp_info,consis_flag,phased_flag,observed_mask=None):
       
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
                    alpha_tminus1_low = self.teacher.alpha_torch[tminus1_low_idx]
                    alpha_tminus1_high = self.teacher.alpha_torch[tminus1_high_idx]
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
                    alpha_t_low = self.teacher.alpha_torch[t_low_idx]
                    alpha_t_high = self.teacher.alpha_torch[t_high_idx]
                    alpha_t = alpha_t_low + (alpha_t_high-alpha_t_low)*(t-t_low_idx)

                    tminus1_low_idx = torch.floor(t_minus1).long()
                    tminus1_high_idx = torch.ceil(t_minus1).long()
                    alpha_tminus1_low = self.teacher.alpha_torch[tminus1_low_idx]
                    alpha_tminus1_high = self.teacher.alpha_torch[tminus1_high_idx]
                    alpha_tminus1 = alpha_tminus1_low + (alpha_tminus1_high-alpha_tminus1_low)*(t_minus1-tminus1_low_idx)
                    
                    diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                    predicted = self.teacher.diffmodel(diff_input,torch.tensor(t).to(self.device), side_info, itp_info,cond_mask)  
                    X0_t = (current_sample-predicted*((1-alpha_t)**0.5))/(alpha_t**0.5)
                    # if s==0:
                    #     x_T = torch.randn_like(observed_data)
                    #     predicted = self.student.diffmodel(diff_input,torch.tensor([self.student.num_steps-1]).to(self.device),side_info,itp_info,cond_mask)
                    #     X0_t = x_T - predicted

      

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
