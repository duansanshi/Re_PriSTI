import pytorch_lightning as pl
from main_model_UfoPri import PriSTI_aqi36
from main_model_itp import PriSTI_aqi36
import torch
import torch.nn.functional as F
import torch.nn as nn
import pickle
import numpy as np
import matplotlib.pyplot as plt
from robust_estimate import *
import time
from  utils import gen_mask


class SidStudentLightningModule(pl.LightningModule):
    def __init__(self, config, device, target_dim=36, seq_len=36,student=None):
        super().__init__()
        # 启用手动优化
        self.automatic_optimization = False

        # 加载均值和标准差
        path = "/home/duanlei/121/AccPriSTI/data/pm25/pm25_meanstd.pk"
        with open(path, "rb") as f:
            self.train_mean, self.train_std = pickle.load(f)

        # 初始化模型
        self.teacher = PriSTI_aqi36(config, device, target_dim, seq_len)
        if student is None:
            self.student = PriSTI_aqi36(config, device, target_dim, seq_len)
        else:
            self.student = student
        self.studentofstudent = PriSTI_aqi36(config, device, target_dim, seq_len)

        # 加载预训练权重
        if student is None:
            self.student.load_state_dict(torch.load("/home/duanlei/121/AccPriSTI/save/aqi36/model.pth"))
        self.teacher.load_state_dict(torch.load("/home/duanlei/121/AccPriSTI/save/aqi36/model.pth"))
        self.studentofstudent.load_state_dict(torch.load("/home/duanlei/121/AccPriSTI/save/aqi36/model.pth"))

        # 冻结教师模型
        self.freeze_teacher()

        # 定义两个优化器
        self.optimizer_studentofstudent = torch.optim.Adam(self.studentofstudent.parameters(), lr=1e-6)
        self.optimizer_student = torch.optim.Adam(self.student.parameters(), lr=1e-6)

        # 可选：初始化步数计数器
        self.step_counter = 0

    def freeze_teacher(self):
        """冻结教师模型的所有参数"""
        for param in self.teacher.parameters():
            param.requires_grad = False
       
    def on_train_epoch_start(self):
        """PyTorch Lightning 使用 on_train_epoch_start 替代 on_epoch_start"""
        self.step_counter = 0

    def training_step(self, batch, batch_idx):
        # 1. 基础数据准备 (与原代码相同)
        (observed_data, observed_mask, observed_tp, gt_mask, for_pattern_mask, 
        _, coeffs, cond_mask, rank_of_cond_mask) = self.student.process_data(batch)
        
        B, K, L = cond_mask.size()
        side_info = self.student.get_side_info(observed_tp, cond_mask)
        itp_info = coeffs.unsqueeze(1)
        eval_mask = observed_mask - cond_mask
        num_eval = eval_mask.sum()

        # --- 步骤 A: 总是执行 Loss1 的计算与更新 (studentofstudent) ---
        
        # 生成 fake_x0 用于训练 studentofstudent
        x_T = torch.randn_like(observed_data)
        diff_input = ((1-cond_mask)*x_T).unsqueeze(1)
        predicted_x0 = self.student.diffmodel(
            diff_input, torch.tensor([self.student.num_steps-1]).to(self.device), 
            side_info, itp_info, cond_mask
        )
        fake_x0 = predicted_x0*(1-cond_mask) + cond_mask*observed_data

        t = torch.randint(0, self.student.num_steps, [B]).to(self.device)
        current_alpha = self.student.alpha_torch[t]
        noise = torch.randn_like(observed_data)
        xt_student = (current_alpha ** 0.5) * fake_x0 + (1.0 - current_alpha) ** 0.5 * noise
        diff_input_student = ((1-cond_mask)*xt_student).unsqueeze(1)

        epsilon_studentofstudent = self.studentofstudent.diffmodel(diff_input_student, t, side_info, itp_info, cond_mask)
        
        loss1 = torch.norm(epsilon_studentofstudent * eval_mask - noise * eval_mask, p=2) ** 2 / num_eval
        self.log("loss1", loss1, prog_bar=True)

        # 更新 studentofstudent (每步都进行)
        self.optimizer_studentofstudent.zero_grad()
        # 注意：如果后续不更新 student，则不需要 retain_graph
        # 但为了逻辑严谨，我们先根据频率判断是否需要 retain_graph
        should_update_student = (self.global_step % 6 == 5) # 每6步中的最后1步更新 student
        
        self.manual_backward(loss1, retain_graph=should_update_student)
        self.optimizer_studentofstudent.step()

        # --- 步骤 B: 有条件地执行 Loss2 的计算与更新 (student) ---
        
        loss2 = None
        if should_update_student:
            # 只有在需要更新 student 时才计算 loss2，节省计算资源
            epsilon_teacher = self.teacher.diffmodel(diff_input_student, t, side_info, itp_info, cond_mask)
            # 重新获取 epsilon_studentofstudent 以获取当前计算图
            epsilon_studentofstudent = self.studentofstudent.diffmodel(diff_input_student, t, side_info, itp_info, cond_mask)
            
            vec1 = epsilon_teacher * eval_mask - epsilon_studentofstudent * eval_mask
            vec2 = epsilon_teacher * eval_mask - noise * eval_mask
            
            L2 = torch.einsum("ijk,ijk->", vec1, vec2) / num_eval
            L1 = torch.norm(epsilon_teacher - epsilon_studentofstudent, p=2) ** 2 / num_eval
            loss2 = L2 - L1
            
            self.log("loss2", loss2, prog_bar=True)
            
            self.optimizer_student.zero_grad()
            self.manual_backward(loss2)
            self.optimizer_student.step()
            
        return {"loss1": loss1, "loss2": loss2}
    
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
        predicted_x0 = self.student.diffmodel(diff_input,torch.tensor([self.student.num_steps-1]).to(self.device),side_info,itp_info,cond_mask)
        loss = (torch.abs(predicted_x0-observed_data)*eval_mask).sum().item()/num_eval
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
            B,K,L = cond_mask.size()
            sample_num = 1
            imputed_samples = torch.zeros(B, sample_num, K, L).to(self.device)
            
            for i in range(sample_num):
                x_T = torch.randn_like(observed_data)
                diff_input = ((1-cond_mask)*x_T).unsqueeze(1)
                sample = self.student.diffmodel(diff_input,torch.tensor([self.student.num_steps-1]).to(self.device),side_info,itp_info,cond_mask)
                imputed_samples[:,i] = sample.detach()
            sample = imputed_samples.median(dim=1).values

            
            for i in range(len(cut_length)):  # to avoid double evaluation
                target_mask[i, ..., 0 : cut_length[i].item()] = 0

            final_sample = sample.permute(0,2,1).to(self.device) #(B,L,K)
            c_target = observed_data.permute(0,2,1)
            eval_points = target_mask.permute(0,2,1)
            observed_points = observed_mask.permute(0,2,1)
            
         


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
    
    
    def configure_optimizers(self):
   
        optimizer_S = torch.optim.AdamW(
            self.student.parameters(), 
            lr=1e-4, 
            betas=(0.9, 0.999)
        )
        optimizer_SOS = torch.optim.AdamW(
            self.studentofstudent.parameters(), 
            lr=1e-4, 
            betas=(0.9, 0.999)
        )
        return [optimizer_SOS,optimizer_S]
    
    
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