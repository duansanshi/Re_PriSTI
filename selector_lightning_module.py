import pytorch_lightning as pl
from main_model_UfoPri import PriSTI_aqi36
import torch
import torch.nn.functional as F
import torch.nn as nn
import pickle
import numpy as np
from selector import WeightModel
K = 36
L = 36
 


class SelectorLightningModule(pl.LightningModule):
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
        self.weight_machine = WeightModel(seq_len=L)

   

    def on_epoch_start(self):
        self.step_counter = 0  
        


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
        noises,samples = self.DDIMimpute_return_noises(observed_data, cond_mask, side_info, self.n_samples, itp_info,eta=1,observed_mask=observed_mask)
        noise_tensor = torch.stack(noises, dim=1) #[B,10,K,L]
        #print(noise_tensor.shape)        
        probs = self.weight_machine(observed_data,cond_mask,noise_tensor)
        # _, max_indices = torch.max(probs, dim=1)

        # one_hot_weights = F.one_hot(max_indices,num_classes=10).float()
        # one_hot_weights = one_hot_weights.view(observed_data.size(0),10,K,L)

        samples_mean = samples.mean(dim=1)
        samples_median = samples.median(dim=1).values
        final_sample = torch.sum(samples * probs, dim=1)
        residual_mean = samples_mean-observed_data
        residual_median = samples_median-observed_data
        residual = final_sample-observed_data
        loss_mean = (residual_mean**2*eval_mask).sum()/num_eval
        loss_median = (residual_median**2*eval_mask).sum()/num_eval
        loss = (residual**2*eval_mask).sum()/num_eval
        print(f"加权loss：{loss}")
        print(f"平均数loss：{loss_mean}")
        print(f"中位数loss：{loss_median}")
        return loss
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.weight_machine.parameters(),lr=0.001)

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
        self.evalpoints_total = 0

    def test_step(self,batch,batch_idx):
        scaler = torch.from_numpy(self.train_std).to(self.device).float()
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
            noises,samples = self.DDIMimpute_return_noises(observed_data, cond_mask, side_info, self.n_samples, itp_info,eta=1,observed_mask=observed_mask)
            print(noises[0].device)
            print(noises[0].shape)
            print(len(noises))

            #self.compute_cosine(observed_data,cond_mask,side_info,self.n_samples,itp_info,observed_mask)
            #samples = self.one_step_impute_epsilon(observed_data, cond_mask, side_info, self.n_samples, itp_info)
            #samples = self.skipping_impute_consistency_epsilon(observed_data, cond_mask, side_info, self.n_samples, itp_info)
            #samples = self.impute(observed_data, cond_mask, side_info, self.n_samples, itp_info)
            #samples = self.DDIMimpute(observed_data, cond_mask, side_info, self.n_samples, itp_info,eta=1,observed_mask=observed_mask)
            #samples = self.skipping_impute_consistency_x0(observed_data, cond_mask, side_info, self.n_samples, itp_info)
            #samples = self.skipping_impute_epsilon_self_condition(observed_data, cond_mask, side_info, self.n_samples, itp_info)   
            #samples = self.skipping_impute_epsilon(observed_data, cond_mask, side_info, self.n_samples, itp_info)  
            #samples = self.skipping_impute_consistency_epsilon(observed_data, cond_mask, side_info, self.n_samples, itp_info)  

            for i in range(len(cut_length)):  # to avoid double evaluation
                target_mask[i, ..., 0 : cut_length[i].item()] = 0

            samples = samples.permute(0,1,3,2).to(self.device) #(B,n_samples,L,K)
            c_target = observed_data.permute(0,2,1)
            eval_points = target_mask.permute(0,2,1)
            observed_points = observed_mask.permute(0,2,1)

            samples_median = samples.median(dim=1)

            mae_current = (
                torch.abs((samples_median.values-c_target)*eval_points)
            )*scaler
            mse_current = (
                ((samples_median.values-c_target)*eval_points)**2
            )*(scaler**2)

            # def percentile_mean(x, lower=0.1, upper=0.9):
            #     # x is the input tensor, lower and upper define the percentile bounds
            #     lower_bound = torch.quantile(x, lower, dim=1, keepdim=True)
            #     upper_bound = torch.quantile(x, upper, dim=1, keepdim=True)
            #     mask = (x >= lower_bound) & (x <= upper_bound)
            #     filtered_x = torch.where(mask, x, torch.tensor(float('nan'), device=x.device))
            #     return torch.nanmean(filtered_x, dim=1)

        
            # #samples_mean = samples.mean(dim=1)
            # for i in range(self.n_samples):
            #     samples_mean = samples[:,i,:,:]

            #     mae_current = (
            #         torch.abs((samples_mean-c_target)*eval_points)
            #     )*scaler
            #     mse_current = (
            #         ((samples_mean-c_target)*eval_points)**2
            #     )*(scaler**2)
            #     print(f"{i}:",mae_current.sum().item()/eval_points.sum().item())
            #     print(f"{i}:",mse_current.sum().item()/eval_points.sum().item())
            
            self.total_mae += mae_current.sum().item()
            self.total_mse += mse_current.sum().item()
            self.evalpoints_total += eval_points.sum().item()
        
    def on_test_epoch_end(self):
            print(self.evalpoints_total)
            MAE = self.total_mae/self.evalpoints_total
            MSE = self.total_mse/self.evalpoints_total

            #logs
            self.log('test_MAE',MAE)
            self.log('test_MSE',MSE)

            self.MAE = MAE
            
            print(f"Test Set Average MAE: {MAE}")
            print(f"Test Set Average MSE: {MSE}")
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

   
    