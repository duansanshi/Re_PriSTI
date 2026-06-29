import pytorch_lightning as pl
from main_model_UfoPri import PriSTI_aqi36
import torch
import torch.nn.functional as F
import torch.nn as nn
import pickle
import numpy as np
import heapq

from predictor_copy import PredictorModel

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def calculate_min_ratio(list1, list2):
    # 获取 list1 中最小的三个值的位置
    min_positions = heapq.nsmallest(3, range(len(list1)), key=lambda i: list1[i])

    # 获取这些位置在 list2 中的值
    corresponding_values = [list2[pos] for pos in min_positions]

    # 获取 list2 中最小的三个值
    list2_min_values = heapq.nsmallest(3, list2)

    # 计算比例，此处改为计数而非使用集合
    common_count = sum(1 for x in corresponding_values if x in list2_min_values)
    ratio = common_count / 3  # 分母为3，因为我们始终比较3个最小值

    return ratio


class PredictorLightningModule(pl.LightningModule):
    def __init__(self,config,device,target_dim=36,seq_len=36):
        super().__init__()
        path = "/home/duanlei/AccPriSTI/data/pm25/pm25_meanstd.pk"
        with open(path, "rb") as f:
            self.train_mean, self.train_std = pickle.load(f)
        self.MAE = 0
        self.list1 = [49,39,29,19]
        self.generator = PriSTI_aqi36(config,device,target_dim,seq_len)
        self.generator.load_state_dict(torch.load("/home/duanlei/AccPriSTI/save/aqi36/model.pth"))
        # 将 generator 的所有参数设置为不可训练
        for param in self.generator.parameters():
            param.requires_grad = False
        self.step_counter = 0 
        self.n_samples = 10
        #self.center_weighter = nn.Linear(self.n_samples,1)
        self.center_weighter = MLP(input_dim=self.n_samples,hidden_dim=64,output_dim=1)
        self.param_c = nn.Parameter(torch.tensor([3], dtype=torch.float32, requires_grad=True))

    def on_train_epoch_start(self):
        self.step_counter = 0 
        self.epoch_loss_tukey = 0  
        self.epoch_loss_median = 0  
        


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
        ) = self.generator.process_data(batch)
        side_info = self.generator.get_side_info(observed_tp, cond_mask)
        itp_info = coeffs.unsqueeze(1)
        eval_mask = observed_mask - cond_mask
        num_eval = eval_mask.sum()
        samples = self.DDIMimpute(observed_data, cond_mask, side_info, self.n_samples, itp_info,eta=1,observed_mask=observed_mask) #(B,10,K,L)
        # B,N,K,L = samples.size()
        # samples_tmp,indices = torch.sort(samples,dim=1)
        # samples_tmp = samples_tmp.permute(0,2,3,1)
        # samples_tmp = samples_tmp.reshape(B*K*L,10)
        
     
        # # 1. 计算中心值
        # center = self.center_weighter(samples_tmp).squeeze(1)
        # center = center.reshape(B, K, L).unsqueeze(1)  # 调整形状以便后续广播
        center = samples.median(dim=1).values.unsqueeze(1)


        # # 2. 计算尺度值，通常是 MAD（中位数绝对偏差）
        mad = torch.median(torch.abs(samples - center), dim=1, keepdim=True).values

        # 3. 计算标准化偏差
        u = (samples - center) / (mad * self.param_c)

        # 4. 计算权重（对于偏差小于1的，计算权重；大于1的权重设为0）
        weights = (1 - u ** 2) ** 2
        weights = torch.where(torch.abs(u) <= 1, weights, torch.zeros_like(weights))

        # 5. 计算加权均值
        weighted_sum = torch.sum(weights * samples, dim=1)
        weight_sum = torch.sum(weights, dim=1)

        # 6. 返回加权均值
        biweight_mean = weighted_sum / weight_sum
      
        loss_tukey = ((biweight_mean-observed_data)**2*eval_mask).sum()/num_eval
        samples_median = samples.median(dim=1).values
        loss_median = ((samples_median-observed_data)**2*eval_mask).sum()/num_eval
        print("tukeyloss:",loss_tukey)
        print("medianloss:",loss_median)
        self.epoch_loss_tukey += loss_tukey
        self.epoch_loss_median += loss_median
        self.step_counter += 1
        return loss_tukey
    
    def on_train_epoch_end(self):
        self.epoch_loss_tukey  = self.epoch_loss_tukey/self.step_counter      
        self.epoch_loss_median = self.epoch_loss_median/self.step_counter                                                                                                                     
        self.log("train_loss_prediction",self.epoch_loss_tukey)
        self.log("train_loss_median",self.epoch_loss_median )
        print(self.param_c)
        # print(self.center_weighter.weight)
        # print(self.center_weighter.bias)
    
    def configure_optimizers(self, lr=1e-3):
        # 获取 center_weighter 和 param_c 的参数
        parameters = [
            #{'params': self.center_weighter.parameters()},
            {'params': [self.param_c]}
        ]

        # 配置 Adam 优化器
        optimizer = torch.optim.Adam(parameters, lr=lr)
        return optimizer
       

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
        samples = self.DDIMimpute(observed_data, cond_mask, side_info, self.n_samples, itp_info,eta=1,observed_mask=observed_mask)
        
        prediction = self.predictor_machine(observed_data,cond_mask,samples)
        median = samples.median(dim=1).values

        loss_median = ((median-observed_data)**2*eval_mask).sum()/num_eval
        loss = ((prediction-observed_data)**2*eval_mask).sum()/num_eval
        print("训练loss:",loss)
        print("medianloss:",loss_median)
        return loss
    
    def on_test_start(self):
        self.total_mae_tukey = 0
        self.total_mse_tukey = 0
        self.total_mae_median = 0
        self.total_mse_median = 0
        self.evalpoints_total = 0

    def test_step(self,batch,batch_idx):
        scaler = torch.from_numpy(self.train_std).to(self.device).float()
        n_samples_test = self.n_samples
        
        #mean_scaler = torch.from_numpy(self.train_mean).to(self.device).float()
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
            side_info = self.generator.get_side_info(observed_tp, cond_mask)
            itp_info = coeffs.unsqueeze(1)
            eval_mask = observed_mask - cond_mask
            target_mask = eval_mask
            num_eval = eval_mask.sum()
            samples = self.DDIMimpute(observed_data, cond_mask, side_info, n_samples_test , itp_info,eta=1,observed_mask=observed_mask)

        
            for i in range(len(cut_length)):  # to avoid double evaluation
                target_mask[i, ..., 0 : cut_length[i].item()] = 0

            samples = samples.permute(0,1,3,2).to(self.device) #(B,n_samples,L,K)

            # B,N,L,K = samples.size()
            # samples_tmp,indices = torch.sort(samples,dim=1)
            # samples_tmp = samples_tmp.permute(0,2,3,1)
            # samples_tmp = samples_tmp.reshape(B*L*K,10)


            # # 1. 计算中心值
            # center = self.center_weighter(samples_tmp).squeeze(1)
            # center = center.reshape(B, L, K).unsqueeze(1)  # 调整形状以便后续广播
            center = samples.median(dim=1).values.unsqueeze(1)


            # # 2. 计算尺度值，通常是 MAD（中位数绝对偏差）
            mad = torch.median(torch.abs(samples - center), dim=1, keepdim=True).values

            # 3. 计算标准化偏差
            u = (samples - center) / (mad * self.param_c)

            # 4. 计算权重（对于偏差小于1的，计算权重；大于1的权重设为0）
            weights = (1 - u ** 2) ** 2
            weights = torch.where(torch.abs(u) <= 1, weights, torch.zeros_like(weights))

            # 5. 计算加权均值
            weighted_sum = torch.sum(weights * samples, dim=1)
            weight_sum = torch.sum(weights, dim=1)

            # 6. 返回加权均值
            biweight_mean = weighted_sum / weight_sum
            
            c_target = observed_data.permute(0,2,1)
            eval_points = target_mask.permute(0,2,1)
            observed_points = observed_mask.permute(0,2,1)
            
        
            samples_median = samples.median(dim=1)
            mae_current_median = (
                torch.abs((samples_median.values-c_target)*eval_points)
            )*scaler
            mse_current_median = (
                ((samples_median.values-c_target)*eval_points)**2
            )*(scaler**2)
            
                
            mae_current_tukey = (
                torch.abs((biweight_mean-c_target)*eval_points)
            )*scaler
            mse_current_tukey = (
                ((biweight_mean-c_target)*eval_points)**2
            )*(scaler**2)

        
            
            self.total_mae_tukey += mae_current_tukey.sum().item()
            self.total_mse_tukey += mse_current_tukey.sum().item()
            self.total_mae_median += mae_current_median.sum().item()
            self.total_mse_median += mse_current_median.sum().item()
            self.evalpoints_total += eval_points.sum().item()
        
    def on_test_epoch_end(self):
            print(self.evalpoints_total)
            MAE_tukey = self.total_mae_tukey/self.evalpoints_total
            MSE_tukey = self.total_mse_tukey/self.evalpoints_total

            MAE_median = self.total_mae_median/self.evalpoints_total
            MSE_median = self.total_mse_median/self.evalpoints_total

            

            
            print(f"Test Set Prediction Average MAE: {MAE_tukey}")
            print(f"Test Set Prediction Average MSE: {MSE_tukey}")
            print(f"Test Set Median Average MAE: {MAE_median}")
            print(f"Test Set Median Average MSE: {MSE_median}")
            pass

    
    

    
    
    
   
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

        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)


        for i in range(n_samples):     
            current_sample = torch.randn_like(observed_data) 
            scale = [1,1,1,1,1,1,1,1,1,1,1] 
            #scale = [0,0,0,0,0,0,0,0,0,0,0,0]
            for s in range(0,len(DDIM_seq1)):
                t = DDIM_seq1[s]
                t_minus1 = DDIM_seq2[s]
                diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                predicted = self.generator.diffmodel(diff_input,torch.tensor(t).to(self.device), side_info, itp_info,cond_mask)   
                if s == -1:
                    X0_t = itp_info.squeeze(1)
                else:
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
                x_tminus1_eta0 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t  + c2*predicted
                eval_mask = observed_mask-cond_mask
                # print(f"第{t_minus1}步随机:",((x_tminus1-observed_data)**2*eval_mask).sum()/eval_mask.sum())
                # print(f"第{t_minus1}步确定:",((x_tminus1_eta0-observed_data)**2*eval_mask).sum()/eval_mask.sum())
                #really important
                if t_minus1 > 25 :
                    current_sample = x_tminus1
                # else:
                #     c2 = ((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5
                #     current_sample = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted
                else :
                    current_sample = X0_t
            imputed_samples[:, i] = current_sample.detach()
        return imputed_samples
    
    def DDIMimpute_return_noises(self, observed_data, cond_mask, side_info, n_samples,itp_info,eta,observed_mask=None):
        noises = []

        # #先密集后疏松
        DDIM_seq1 = self.list1
        DDIM_seq2 = DDIM_seq1[1:]
        DDIM_seq2.append(0)
        #先疏松后密集
        #DDIM_seq1 = generate_descending_sequence(17)
        #DDIM_seq1 = [99,8]
        

        B, K, L = observed_data.shape

        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)


        for i in range(n_samples):     
            current_sample = torch.randn_like(observed_data) 
            noises.append(current_sample)
            scale = [1,1,1,1,1,1,1,1,1,1,1] 
            #scale = [0,0,0,0,0,0,0,0,0,0,0,0]
            for s in range(0,len(DDIM_seq1)):
                t = DDIM_seq1[s]
                t_minus1 = DDIM_seq2[s]
                diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                predicted = self.generator.diffmodel(diff_input,torch.tensor(t).to(self.device), side_info, itp_info,cond_mask)   
                if s == -1:
                    X0_t = itp_info.squeeze(1)
                else:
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
                x_tminus1_eta0 = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t  + c2*predicted
                eval_mask = observed_mask-cond_mask
                # print(f"第{t_minus1}步随机:",((x_tminus1-observed_data)**2*eval_mask).sum()/eval_mask.sum())
                # print(f"第{t_minus1}步确定:",((x_tminus1_eta0-observed_data)**2*eval_mask).sum()/eval_mask.sum())
                #really important
                if t_minus1 > 25 :
                    current_sample = x_tminus1
                # else:
                #     c2 = ((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5
                #     current_sample = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted
                else :
                    current_sample = X0_t
            imputed_samples[:, i] = current_sample.detach()
        return noises,imputed_samples
  
    
    def showcoeff(self):
        for t in range(0,100):
            # sigma = (
            #                 (1.0 - self.generator.alpha[t - 1]) / (1.0 - self.generator.alpha[t]) * self.generator.beta[t]
            #             ) ** 0.5
            # coeff = (self.generator.beta[t]**2)/(2*sigma**2*self.generator.alpha_hat[t]*(1-self.generator.alpha_torch[t]))
            coeff1 = 1/self.generator.alpha_torch[t]**0.5
            coeff2 = (1-self.generator.alpha_torch[t])**0.5/self.generator.alpha_torch[t]**0.5
            print(f"{t}:{coeff1},{coeff2}")

   
    