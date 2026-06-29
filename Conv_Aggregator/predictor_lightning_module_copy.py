import pytorch_lightning as pl
from main_model_UfoPri import PriSTI_aqi36
import torch
import torch.nn.functional as F
import torch.nn as nn
import pickle
import numpy as np
import heapq
import yaml
from ppredictor import Predictor
#from predictor_copy import PredictorModel
from predictor_median import PredictorModel_Median
K = 36
L = 36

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
path = "/home/duanlei/data/AccPriSTI/config/base.yaml"
with open(path, "r") as f:
    config = yaml.safe_load(f)

config["model"]["is_unconditional"] = False
config["model"]["target_strategy"] = "hybrid"
config["diffusion"]["adj_file"] = 'AQI36'
config["seed"] = 42


class PredictorLightningModule(pl.LightningModule):
    def __init__(self,config,device,target_dim=36,seq_len=36):
        super().__init__()
        path = "/home/duanlei/data/AccPriSTI/data/pm25/pm25_meanstd.pk"
        with open(path, "rb") as f:
            self.train_mean, self.train_std = pickle.load(f)
        self.MAE = 0
        self.list1 = [49,39,29,19]
        self.generator = PriSTI_aqi36(config,device,target_dim,seq_len)
        self.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/aqi36/model.pth"))
        # 将 generator 的所有参数设置为不可训练
        for param in self.generator.parameters():
            param.requires_grad = False
        self.step_counter = 0 
        self.n_samples = 10
        self.predictor_machine = Predictor(config,inputdim=11,target_dim=36,is_itp=True)
        #self.predictor_machine = PredictorModel(seq_length=self.n_samples)
        #self.predictor_machine = PredictorModel_Median(seq_length=self.n_samples)

    def on_train_epoch_start(self):
        self.step_counter = 0 
        self.epoch_loss_pre = 0  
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
        samples = self.DDIMimpute(observed_data, cond_mask, side_info, self.n_samples, itp_info,eta=1,observed_mask=observed_mask)
        samples,indices = torch.sort(samples,dim=1)

        prediction = self.predictor_machine(observed_data,cond_mask,samples,samples.median(dim=1).values)
        #prediction = self.predictor_machine(samples,torch.tensor(99),side_info,itp_info,cond_mask)
        #prediction = self.predictor_machine(observed_data,cond_mask,samples)
        median = samples.median(dim=1).values
        # 计算 prediction 和 median 的 Huber 损失
        #loss = F.smooth_l1_loss(prediction, observed_data, reduction='none') * eval_mask
        loss = F.smooth_l1_loss(prediction, observed_data, reduction='none') * eval_mask
        loss = loss.sum() / num_eval

        loss_median = F.smooth_l1_loss(median, observed_data, reduction='none') * eval_mask
        loss_median = loss_median.sum() / num_eval

        print("训练loss:", loss)
        print("medianloss:", loss_median)

        self.epoch_loss_pre += loss
        self.epoch_loss_median += loss_median
        self.step_counter += 1
        return loss
    
    def on_train_epoch_end(self):
        self.epoch_loss_pre  = self.epoch_loss_pre/self.step_counter      
        self.epoch_loss_median = self.epoch_loss_median/self.step_counter                                                                                                                     
        self.log("train_loss_prediction",self.epoch_loss_pre)
        self.log("train_loss_median",self.epoch_loss_median )
   
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.predictor_machine.parameters(),lr=0.0001)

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
        samples,indices = torch.sort(samples,dim=1)
        #prediction = self.predictor_machine(samples,torch.tensor(99),side_info,itp_info,cond_mask)
        prediction = self.predictor_machine(observed_data,cond_mask,samples,samples.median(dim=1).values)
        #prediction = self.predictor_machine(observed_data,cond_mask,samples)
        median = samples.median(dim=1).values
        
        loss_median = ((median-observed_data)**2*eval_mask).sum()/num_eval
        loss = ((prediction-observed_data)**2*eval_mask).sum()/num_eval
        self.log("val_loss",loss)
        self.log("median_loss",loss_median)
        return loss
    
    def on_test_start(self):
        self.total_mae = 0
        self.total_mse = 0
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
            samples,indices = torch.sort(samples,dim=1)
            prediction = self.predictor_machine(samples,torch.tensor(99),side_info,itp_info,cond_mask)
            #prediction = self.predictor_machine(observed_data,cond_mask,samples)
            #prediction = self.predictor_machine(observed_data,cond_mask,samples,samples.median(dim=1).values)

            prediction = prediction.permute(0,2,1).to(self.device) #(B,L,K)
            
        
            for i in range(len(cut_length)):  # to avoid double evaluation
                target_mask[i, ..., 0 : cut_length[i].item()] = 0

            samples = samples.permute(0,1,3,2).to(self.device) #(B,n_samples,L,K)
            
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
            
                
            mae_current = (
                torch.abs((prediction-c_target)*eval_points)
            )*scaler
            mse_current = (
                ((prediction-c_target)*eval_points)**2
            )*(scaler**2)

        
            
            self.total_mae += mae_current.sum().item()
            self.total_mse += mse_current.sum().item()
            self.total_mae_median += mae_current_median.sum().item()
            self.total_mse_median += mse_current_median.sum().item()
            self.evalpoints_total += eval_points.sum().item()
        
    def on_test_epoch_end(self):
            print(self.evalpoints_total)
            MAE_pre = self.total_mae/self.evalpoints_total
            MSE_pre = self.total_mse/self.evalpoints_total

            MAE_median = self.total_mae_median/self.evalpoints_total
            MSE_median = self.total_mse_median/self.evalpoints_total

            

            
            print(f"Test Set Prediction Average MAE: {MAE_pre}")
            print(f"Test Set Prediction Average MSE: {MSE_pre}")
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
                predicted = self.generator.diffmodel(diff_input, torch.tensor(t).to(self.device), side_info,itp_info,cond_mask)   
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

   
    