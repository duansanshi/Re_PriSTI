import pytorch_lightning as pl
from main_model_UfoPri import PriSTI_MetrLA
import torch
import torch.nn.functional as F
import torch.nn as nn
import pickle
from robust_estimate import *
import time

class OutputNormalizeAdapter(nn.Module):
    def __init__(self):
        super(OutputNormalizeAdapter, self).__init__()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 使用 Sigmoid 函数将x的值归一化到0和1之间
        normalized_x = self.sigmoid(x)
        return normalized_x
    


class UfoPriLightningModule(pl.LightningModule):
    def __init__(self,config,device,target_dim=36,seq_len=36):
        super().__init__()
        path = "/home/duanlei/AccPriSTI/data/metr_la/metr_meanstd.pk"
        with open(path, "rb") as f:
            self.train_mean, self.train_std = pickle.load(f)
        self.MAE = 0
        self.MSE = 0
        self.list1 = [49,42,35,27,13]
        self.generator = PriSTI_MetrLA(config,device,target_dim,seq_len)
        self.discriminator = PriSTI_MetrLA(config,device,target_dim,seq_len)
        self.generator.load_state_dict(torch.load("/home/duanlei/AccPriSTI/save/metr_la/model.pth"))
        self.discriminator.load_state_dict(torch.load("/home/duanlei/AccPriSTI/save/metr_la/model.pth"))
        self.factor_KL = 1.0
        self.automatic_optimization = False
        self.step_counter = 0 
        self.skipping_steps = 10
        self.n_samples = 10
        self.adapter = OutputNormalizeAdapter()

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
        path = f"/home/duanlei/AccPriSTI/sample_metrla1/sample_{self.step_counter}.pt"
        side_info = self.generator.get_side_info(observed_tp, cond_mask)
        itp_info = coeffs.unsqueeze(1)
        eval_mask = observed_mask - cond_mask
        num_eval = eval_mask.sum()
        x_T = torch.randn_like(observed_data)
        diff_input = ((1-cond_mask)*x_T).unsqueeze(1)
        samples = self.DDIMimpute(observed_data, cond_mask, side_info, 10, itp_info,eta=1)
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
            x0_partial = self.generator.diffmodel(total_input_x_t,t,  side_info, itp_info, cond_mask) 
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
        ) = self.generator.process_data(batch)

        with torch.no_grad():
            cond_mask = gt_mask
            target_mask = observed_mask - cond_mask
            side_info = self.generator.get_side_info(observed_tp, cond_mask)
            itp_info = coeffs.unsqueeze(1)
            #samples = self.skipping_impute_consistency_epsilon(observed_data, cond_mask, side_info, self.n_samples, itp_info)
            #samples = self.impute(observed_data, cond_mask, side_info, self.n_samples, itp_info)
            samples = self.DDIMimpute(observed_data, cond_mask, side_info, self.n_samples, itp_info,eta=1)
            #samples = self.FastSTI_Sampling_order2(observed_data, cond_mask, side_info, self.n_samples, itp_info)
            #samples = self.FastSTI_Sampling_order4(observed_data, cond_mask, side_info, self.n_samples, itp_info)
            #samples = self.skipping_impute_epsilon_self_condition(observed_data, cond_mask, side_info, self.n_samples, itp_info)   
            #samples = self.skipping_impute_epsilon(observed_data, cond_mask, side_info, self.n_samples, itp_info)  
            #samples = self.skipping_impute(observed_data, cond_mask, side_info, self.n_samples, itp_info)  

            for i in range(len(cut_length)):  # to avoid double evaluation
                target_mask[i, ..., 0 : cut_length[i].item()] = 0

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
            
            self.total_var += variance.sum().item()
            self.total_mae += mae_current.sum().item()
            self.total_mse += mse_current.sum().item()
            self.total_mre += mre_current.sum().item()
            self.evalpoints_total += eval_points.sum().item()
        
    def on_test_epoch_end(self):
            self.test_end_time = time.time()  # 记录测试结束时间
            test_duration = self.test_end_time - self.test_start_time  # 计算耗时
            
            print(self.evalpoints_total)
            MAE = self.total_mae / self.evalpoints_total
            MSE = self.total_mse / self.evalpoints_total
            MRE = self.total_mre / self.evalpoints_total
            Variance = self.total_var / self.evalpoints_total
            
            # logs
            self.log('test_MAE', MAE)
            self.log('test_MSE', MSE)
            self.log('test_MRE', MRE)
            self.log('test_duration', test_duration)  # 记录耗时

            self.MAE = MAE
            self.MSE = MSE
            self.MRE = MRE

            print(f"Test Set Average MAE: {MAE}")
            print(f"Test Set Average MSE: {MSE}")
            print(f"Test Set Average MRE: {MRE}")
            print(f"Test Set Average Variance: {Variance}")
            print(f"Test Set Total Duration: {test_duration:.2f} seconds")  # 打印总耗时
            pass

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
                    if t_minus1 > 10:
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
                c2 = (1 - self.generator.alpha_torch[t_minus1])**0.5
                # x_tminus1_eta0 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t  + c2*predicted
                # eval_mask = observed_mask-cond_mask
                # print(f"第{t_minus1}步随机误差:",((x_tminus1-observed_data)**2*eval_mask).sum()/eval_mask.sum())
                # print(f"第{t_minus1}步确定误差:",((x_tminus1_eta0-observed_data)**2*eval_mask).sum()/eval_mask.sum())
                #really important
                #current_sample = x_tminus1
                if t_minus1 > 10 :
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
    
    # 定义四阶 Runge-Kutta 方法
    def runge_kutta_fourth_order(self, x_t, t,delta_t, cond_mask, side_info, itp_info):


        
        # 定义ODE右侧函数 f，基于 ν 表达式
        def f(x, t):

            diff_input = ((1 - cond_mask) * x).unsqueeze(1)  # (B,1,K,L)
            epsilon_t = self.generator.diffmodel(diff_input,torch.tensor([t]).to(self.device), side_info,  itp_info, cond_mask)
            return epsilon_t
            
         
        def nu(x,e_t,t,t_minus1):
            alpha_t = self.generator.alpha_torch[t]
            alpha_t_minus1 = self.generator.alpha_torch[t_minus1]    
            res = (alpha_t_minus1**0.5/alpha_t**0.5)*x_t-((alpha_t_minus1-alpha_t)/(alpha_t**0.5*(((1-alpha_t_minus1)*alpha_t)**0.5+((1-alpha_t)*alpha_t_minus1)**0.5 )))*e_t
            return res  

        et_1 = f(x_t, t)
        xt_1 = nu(x_t, et_1, t, int(t + delta_t / 2))
        et_2 = f(xt_1, int(t + delta_t / 2))
        xt_2 = nu(x_t, et_2, t, int(t + delta_t / 2))
        et_3 = f(xt_2, int(t + delta_t / 2))
        xt_3 = nu(x_t, et_3, t, int(t + delta_t))
        et_4 = f(xt_3, int(t + delta_t))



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
            alpha_t = self.generator.alpha_torch[t]
            alpha_t_minus1 = self.generator.alpha_torch[t_minus1]    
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
        T = 50  # 总采样步数
        B, K, L = observed_data.shape
        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)
        delta_t = -1
        for i in range(n_samples):
            t = T-1
            x_T = torch.randn_like(observed_data)  # 初始高斯噪声
            x_t = x_T
            gradients = []  # 缓存梯度

            cnt = 0
            #while t > 0 and cnt<6:
            while t > 0:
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