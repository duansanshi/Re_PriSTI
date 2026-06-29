import pytorch_lightning as pl
from main_model_UfoPri import PriSTI_aqi36
import torch
import torch.nn.functional as F
import torch.nn as nn
import pickle

class UfoPriLightningModule(pl.LightningModule):
    def __init__(self,config,device,target_dim=36,seq_len=36):
        super().__init__()
        self.list1 = []
        self.n_samples = 10
        self.skipping_steps = 10
        self.total_mae = 0
        self.total_mse = 0
        self.evalpoints_total = 0
        self.epsilon_predictor = PriSTI_aqi36(config,device,target_dim,seq_len)
        self.x0_predictor = PriSTI_aqi36(config,device,target_dim,seq_len)
        self.epsilon_predictor.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/aqi36/model.pth"))
        self.x0_predictor.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/pm25_outsample_20240924_113802/model.pth"))
        with open("/home/duanlei/data/AccPriSTI/data/pm25/pm25_meanstd.pk", "rb") as f:
            self.train_mean, self.train_std = pickle.load(f)

    def test_for_x0_consistency(self,t,t_minus1,diff_input_t,diff_input_tminus1,observed_data,side_info,itp_info,cond_mask,observed_mask):
        scaler = torch.from_numpy(self.train_std).to(self.device).float()
        eval_mask = observed_mask-cond_mask
        num_eval = eval_mask.sum()
        x0_t = self.x0_predictor.diffmodel(diff_input_t,side_info,torch.tensor([t]).to(self.device),itp_info,cond_mask)
        x0_tminus1 = self.x0_predictor.diffmodel(diff_input_tminus1,side_info,torch.tensor([t_minus1]).to(self.device),itp_info,cond_mask)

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
        epsilon0_t = self.epsilon_predictor.diffmodel(diff_input_t,side_info,torch.tensor([t]).to(self.device),itp_info,cond_mask)
        epsilon0_tminus1 = self.epsilon_predictor.diffmodel(diff_input_tminus1,side_info,torch.tensor([t_minus1]).to(self.device),itp_info,cond_mask)

        coeff1_t = 1/(self.epsilon_predictor.alpha_torch[t])**0.5
        coeff2_t = (1-self.epsilon_predictor.alpha_torch[t])**0.5
        x0_t = coeff1_t*(x_t-coeff2_t*epsilon0_t)

        coeff1_tminus1 = 1/(self.epsilon_predictor.alpha_torch[t_minus1])**0.5
        coeff2_tminus1 = (1-self.epsilon_predictor.alpha_torch[t_minus1])**0.5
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
    
    def test_for_all(self,t,t_minus1,diff_input_t,side_info,itp_info,cond_mask,observed_mask,x_t,x_tminus1):
        scaler = torch.from_numpy(self.train_std).to(self.device).float()
        eval_mask = observed_mask-cond_mask
        num_eval = eval_mask.sum()

        epsilon0_t = self.epsilon_predictor.diffmodel(diff_input_t,side_info,torch.tensor([t]).to(self.device),itp_info,cond_mask)


        coeff1_t = 1/(self.epsilon_predictor.alpha_torch[t])**0.5
        coeff2_t = (1-self.epsilon_predictor.alpha_torch[t])**0.5
        x0_t_epsilon = coeff1_t*(x_t-coeff2_t*epsilon0_t)

        coeff1 = (self.epsilon_predictor.alpha_torch[t_minus1]**0.5)*self.epsilon_predictor.beta[t]/(1-self.epsilon_predictor.alpha_torch[t])
        coeff2 = (self.epsilon_predictor.alpha_hat[t]**0.5)*(1-self.epsilon_predictor.alpha_torch[t_minus1])/(1-self.epsilon_predictor.alpha_torch[t])
        x_tminus1_epsilon = coeff1*x0_t_epsilon + coeff2*x_t

        x0_t = self.x0_predictor.diffmodel(diff_input_t,side_info,torch.tensor([t]).to(self.device),itp_info,cond_mask)  
        coeff11 = (self.x0_predictor.alpha_torch[t_minus1]**0.5)*self.x0_predictor.beta[t]/(1-self.x0_predictor.alpha_torch[t])
        coeff22 = (self.x0_predictor.alpha_hat[t]**0.5)*(1-self.x0_predictor.alpha_torch[t_minus1])/(1-self.x0_predictor.alpha_torch[t])
        x_tminus1_x0 = coeff11*x0_t + coeff22*x_t

        for i in range(1,100):
            coeff = (self.epsilon_predictor.alpha_torch[i-1]**0.5)*self.epsilon_predictor.beta[i]/(1-self.epsilon_predictor.alpha_torch[i])
            print(f"{i}:{coeff}")
            print(f"{i}:{self.epsilon_predictor.alpha_torch[i]}")
        print("x0 predictor xt-1误差:",((x_tminus1_x0 - x_tminus1)**2*eval_mask).sum()/(num_eval if num_eval>0 else 1))
        print("epsilon predictor xt-1误差:",((x_tminus1_epsilon - x_tminus1)**2*eval_mask).sum()/(num_eval if num_eval>0 else 1))
        #print("一致性误差:",((x_tminus1_epsilon - x_tminus1_x0)**2*eval_mask).sum()/(num_eval if num_eval>0 else 1))
        print("一致性误差:",((x0_t_epsilon-x0_t)**2*eval_mask).sum()/(num_eval if num_eval>0 else 1))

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
        ) = self.epsilon_predictor.process_data(batch)

        with torch.no_grad():
            cond_mask = gt_mask
            target_mask = observed_mask - cond_mask
            side_info = self.epsilon_predictor.get_side_info(observed_tp, cond_mask)
            itp_info = coeffs.unsqueeze(1)  
            samples = self.skipping_impute_epsilon(observed_data, cond_mask, side_info, self.n_samples, itp_info)  
            #samples = self.skipping_impute_consistency_epsilon(observed_data, cond_mask, side_info, self.n_samples, itp_info) 
            for i in range(len(cut_length)):  # to avoid double evaluation
                target_mask[i, ..., 0 : cut_length[i].item()] = 0

            samples = samples.permute(0,1,3,2).to(self.device)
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

    

    def skipping_impute_epsilon(self,observed_data,cond_mask,side_info,n_samples,itp_info):
        B,K,L = observed_data.shape
        list1 = self.list1
        list2 = list1[1:]
        list2.append(0)
        imputed_samples = torch.zeros(B,n_samples,K,L)
        # K是hybrid的次数
        k = 1

        for i in range(n_samples):
            cnt = 0 #cnt<=k时采用x0采样
            current_sample = torch.randn_like(observed_data)
            
            while cnt < len(list1):
                #print(cnt)
                if cnt < k:
                    t = list1[cnt]
                    t_minus1 = list2[cnt]
                    diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                    # predicted_x0 = self.x0_predictor.diffmodel(diff_input,side_info,torch.tensor([t]).to(self.device),itp_info,cond_mask)
                    # noise = torch.randn_like(current_sample)
                    # if t_minus1 > 10:
                    #     alpha_t_minus1 = self.x0_predictor.alpha_torch[t_minus1] #实际上是alpha杠
                    #     xt_minus1 = (alpha_t_minus1**0.5)*predicted_x0 + (1.0 - alpha_t_minus1)**0.5*noise
                    #     current_sample = xt_minus1
                    # else:
                    #     current_sample = predicted_x0
                    predicted_epsilon = self.x0_predictor.diffmodel(diff_input,side_info,torch.tensor([t]).to(self.device),itp_info,cond_mask)
                    coeff1_t = 1/(self.epsilon_predictor.alpha_torch[t])**0.5
                    coeff2_t = (1-self.epsilon_predictor.alpha_torch[t])**0.5
                    x0_t_epsilon = coeff1_t*(current_sample-coeff2_t*predicted_epsilon)
                    noise = torch.randn_like(current_sample)
                    if t_minus1 > 10:
                        alpha_t_minus1 = self.x0_predictor.alpha_torch[t_minus1] #实际上是alpha杠
                        xt_minus1 = (alpha_t_minus1**0.5)*x0_t_epsilon + (1.0 - alpha_t_minus1)**0.5*noise
                        current_sample = xt_minus1
                    else:
                        current_sample = x0_t_epsilon
                else:
                    t = list1[cnt]
                    t_minus1 = list2[cnt]
                    diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                    predicted_epsilon = self.epsilon_predictor.diffmodel(diff_input,side_info,torch.tensor([t]).to(self.device),itp_info,cond_mask)
                    coeff1_t = 1/(self.epsilon_predictor.alpha_torch[t])**0.5
                    coeff2_t = (1-self.epsilon_predictor.alpha_torch[t])**0.5
                    x0_t_epsilon = coeff1_t*(current_sample-coeff2_t*predicted_epsilon)

                    noise = torch.randn_like(current_sample)
                    if t_minus1 > 25 :
                        alpha_t_minus1 = self.epsilon_predictor.alpha_torch[t_minus1] #实际上是alpha杠
                        xt_minus1 = (alpha_t_minus1**0.5)*x0_t_epsilon + (1.0 - alpha_t_minus1)**0.5*noise
                        current_sample = xt_minus1
                    else :
                        current_sample = x0_t_epsilon
                cnt += 1
            imputed_samples[:,i] = current_sample.detach()
        return imputed_samples
    
    def skipping_impute_consistency_epsilon(self,observed_data,cond_mask,side_info,n_samples,itp_info):
        B,K,L = observed_data.shape
        # current_sample = torch.randn_like(observed_data)
        # diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
        # predicted_x0 = self.x0_predictor.diffmodel(diff_input,side_info,torch.tensor([self.x0_predictor.num_steps-1]).to(self.device),itp_info,cond_mask)
        # itp_info = (predicted_x0*(1-cond_mask)+observed_data*cond_mask).unsqueeze(1)
       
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
                    predicted_epsilon = self.epsilon_predictor.diffmodel(diff_input,side_info,torch.tensor([t]).to(self.device),itp_info,cond_mask)
                    coeff1_t = 1/(self.epsilon_predictor.alpha_torch[t])**0.5
                    coeff2_t = (1-self.epsilon_predictor.alpha_torch[t])**0.5
                    x0_t_epsilon = coeff1_t*(current_sample-coeff2_t*predicted_epsilon)

         
                    scale = 1
                    noise = torch.randn_like(current_sample)
                    alpha_t_minus1 = self.epsilon_predictor.alpha_torch[t_minus1] #实际上是alpha杠
                    xt_minus1 = (alpha_t_minus1**0.5)*x0_t_epsilon + scale*(1.0 - alpha_t_minus1)**0.5*noise
                    if t_minus1 > 25:
                        current_sample = xt_minus1
                    else:
                        current_sample = x0_t_epsilon
                    # if t_minus1==0:
                    #     current_sample = x0_t_epsilon
                    # else:
                    #     current_sample = xt_minus1
                else:
                    x0_t_cond = itp_info.squeeze()
                    scale = 1
                    noise = torch.randn_like(current_sample)
                    alpha_t_minus1 = self.epsilon_predictor.alpha_torch[t_minus1] #实际上是alpha杠
                    xt_minus1 = (alpha_t_minus1**0.5)*x0_t_cond + scale*(1.0 - alpha_t_minus1)**0.5*noise
                    current_sample = xt_minus1
                

                
                s += 1
            imputed_samples[:,i] = current_sample.detach()
            itp_info = (imputed_samples.median(dim=1).values.to(self.device)*(1-cond_mask)+cond_mask*observed_data).unsqueeze(1)



            imputed_samples1 = torch.zeros(B,n_samples,K,L)

        for i in range(n_samples):
            current_sample = torch.randn_like(observed_data)

            s = 0
            while s < len(list1):
                t = list1[s]        
                t_minus1 = list2[s]
                if s>=0:
                    diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                    predicted_epsilon = self.epsilon_predictor.diffmodel(diff_input,side_info,torch.tensor([t]).to(self.device),itp_info,cond_mask)
                    coeff1_t = 1/(self.epsilon_predictor.alpha_torch[t])**0.5
                    coeff2_t = (1-self.epsilon_predictor.alpha_torch[t])**0.5
                    x0_t_epsilon = coeff1_t*(current_sample-coeff2_t*predicted_epsilon)

         
                    scale = 1
                    noise = torch.randn_like(current_sample)
                    alpha_t_minus1 = self.epsilon_predictor.alpha_torch[t_minus1] #实际上是alpha杠
                    xt_minus1 = (alpha_t_minus1**0.5)*x0_t_epsilon + scale*(1.0 - alpha_t_minus1)**0.5*noise
                    if t_minus1 > 25:
                        current_sample = xt_minus1
                    else:
                        current_sample = x0_t_epsilon
                    # if t_minus1==0:
                    #     current_sample = x0_t_epsilon
                    # else:
                    #     current_sample = xt_minus1
                else:
                    x0_t_cond = itp_info.squeeze()
                    scale = 1
                    noise = torch.randn_like(current_sample)
                    alpha_t_minus1 = self.epsilon_predictor.alpha_torch[t_minus1] #实际上是alpha杠
                    xt_minus1 = (alpha_t_minus1**0.5)*x0_t_cond + scale*(1.0 - alpha_t_minus1)**0.5*noise
                    current_sample = xt_minus1
                

                
                s += 1
            imputed_samples1[:,i] = current_sample.detach()

        return imputed_samples1