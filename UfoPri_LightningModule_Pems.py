import pytorch_lightning as pl
from main_model_UfoPri import PriSTI_PemsBAY
import torch
import torch.nn.functional as F
import torch.nn as nn
import pickle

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
        path = "/home/duanlei/data/AccPriSTI/data/pems_bay/pems_meanstd.pk"
        with open(path, "rb") as f:
            self.train_mean, self.train_std = pickle.load(f)
        self.MAE = 0
        self.list1 = [49,42,35,27,13]
        self.generator = PriSTI_PemsBAY(config,device,target_dim,seq_len)
        self.discriminator = PriSTI_PemsBAY(config,device,target_dim,seq_len)
        self.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/pems_bay/model.pth"))
        self.discriminator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/pems_bay/model.pth"))
        self.factor_KL = 1.0
        self.automatic_optimization = False
        self.step_counter = 0 
        self.skipping_steps = 10
        self.n_samples = 10
        self.adapter = OutputNormalizeAdapter()

    def on_epoch_start(self):
        self.step_counter = 0  
    


    def training_step(self, batch, batch_idx):
        # if self.current_epoch == 0:
        #     return None
        opt_d,opt_g= self.optimizers()
        #Sample x0 : observed_data Condition:side_info,itp_info 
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
        #Sample t from Uniform(1,...T-1),
        B,K,L = observed_data.shape
        t = torch.randint(1,self.generator.num_steps,[B])
        t_minus1 = torch.clamp(t - self.skipping_steps, min=0)


        #Get xt-1 from x0, get xt from xt-1
        alpha_t_minus1 = self.generator.alpha_torch[t_minus1] #实际上是alpha杠
        noise = torch.randn_like(observed_data)
        x_t_minus1 = (alpha_t_minus1**0.5)*observed_data + (1.0 - alpha_t_minus1)**0.5*noise

        alpha_t = self.generator.alpha_torch[t] #实际上是alpha杠
        noise1 = torch.randn_like(observed_data)
        x_t = (alpha_t/alpha_t_minus1)**0.5*x_t_minus1 + (1.0-(alpha_t/alpha_t_minus1))**0.5*noise1


        #Get xt-1' where q(xt-1|x0') x0'=G(xt,t,Condition)
        total_input = self.generator.set_input_to_diffmodel(x_t,observed_data,cond_mask)
        x0_partial = self.generator.diffmodel(total_input,t,side_info,itp_info,cond_mask)
        noise2 = torch.randn_like(observed_data)
        x_t_minus1_partial = (alpha_t_minus1**0.5)*x0_partial + (1.0 - alpha_t_minus1)**0.5*noise2

        #Get G/D loss max D min G
        total_input_tminus1 = self.discriminator.set_input_to_diffmodel(x_t_minus1,observed_data,cond_mask)
        total_input_tminus1_partial = self.discriminator.set_input_to_diffmodel(x_t_minus1_partial,observed_data,cond_mask)
        
        # print("True label")
        # print(self.adapter(self.discriminator.diffmodel(total_input_tminus1,side_info,t,itp_info,cond_mask))*eval_mask)
        # print("False label")
        # print(self.adapter(self.discriminator.diffmodel(total_input_tminus1_partial,side_info,t,itp_info,cond_mask))*eval_mask)

    
        D_real = self.discriminator.diffmodel(total_input_tminus1,side_info,t,itp_info,cond_mask)
        D_fake = self.discriminator.diffmodel(total_input_tminus1_partial,side_info,t,itp_info,cond_mask)
        loss_D = F.softplus(-D_real)*eval_mask + F.softplus(D_fake)*eval_mask
        loss_D = loss_D.sum()/ (num_eval if num_eval > 0 else 1)
        # print("loss_D")
        # print(loss_D.item())
        self.log('loss_D', loss_D, on_step=True, on_epoch=True, prog_bar=True, logger=True)

        self.manual_backward(loss_D,retain_graph=True)
        opt_d.step()
        opt_d.zero_grad()

             

        # 如果当前 epoch 大于 0，则更新生成器 G
        # if self.current_epoch > 0:
        # loss_G = torch.log(1.0-self.adapter(self.discriminator.diffmodel(total_input_tminus1_partial,side_info,t-1,itp_info,cond_mask))+epsilon) + self.factor_KL*F.mse_loss(observed_data,x0_partial)
        output = self.discriminator.diffmodel(total_input_tminus1_partial,side_info,t,itp_info,cond_mask)
        Generator_adv_Loss = F.softplus(-output)*eval_mask
        KL_Loss = self.factor_KL*(observed_data-x0_partial)**2*eval_mask
        print("KL_loss:",KL_Loss)
        loss_G = Generator_adv_Loss + KL_Loss
        loss_G = loss_G.sum()/ (num_eval if num_eval > 0 else 1)
        self.log('loss_G', loss_G, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log('KL_Loss',KL_Loss.sum()/(num_eval if num_eval > 0 else 1), on_step=True, on_epoch=True, prog_bar=True, logger=True)

        self.manual_backward(loss_G)
        opt_g.step()
        opt_g.zero_grad()

        return {
            'loss_D':loss_D,
            'loss_G':loss_G
        }
            
        # if self.current_epoch > 0:
        #     return {
        #     'loss_D':loss_D,
        #     'loss_G':loss_G
        #                     }
        # return loss_D
    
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
        #self.all_masks = []  # 存储每个 batch 的 mask
        self.all_mre = []          # 存储所有 MRE 值
      

    def test_step(self, batch, batch_idx):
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
            path = f"/home/duanlei/data/AccPriSTI/mask_saved/small_mre_masks_batch_{self.cnt}.pt"
            cond_mask = torch.load(path).to(self.device)
            #cond_mask = gt_mask
            target_mask = observed_mask - cond_mask
            side_info = self.generator.get_side_info(observed_tp, cond_mask)
            itp_info = coeffs.unsqueeze(1)
            #samples = self.skipping_impute_consistency_epsilon(observed_data, cond_mask, side_info, self.n_samples, itp_info)
            #samples = self.impute(observed_data, cond_mask, side_info, self.n_samples, itp_info)
            samples = self.DDIMimpute(observed_data, cond_mask, side_info, self.n_samples, itp_info,eta=0)
            #samples = self.skipping_impute_epsilon_self_condition(observed_data, cond_mask, side_info, self.n_samples, itp_info)   
            #samples = self.skipping_impute_epsilon(observed_data, cond_mask, side_info, self.n_samples, itp_info)  
            #samples = self.skipping_impute(observed_data, cond_mask, side_info, self.n_samples, itp_info)  

            for i in range(len(cut_length)):  # to avoid double evaluation
                target_mask[i, ..., 0 : cut_length[i].item()] = 0

            samples = samples.permute(0, 1, 3, 2).to(self.device)
            c_target = observed_data.permute(0, 2, 1)
            eval_points = target_mask.permute(0, 2, 1)
            observed_points = observed_mask.permute(0, 2, 1)

            samples_median = samples.median(dim=1).values

            def tukey_biweight(samples, dim, c=4.685):
                center = torch.median(samples, dim=dim, keepdim=True).values
                mad = torch.median(torch.abs(samples - center), dim=dim, keepdim=True).values
                u = (samples - center) / (mad * c)
                weights = (1 - u ** 2) ** 2
                weights = torch.where(torch.abs(u) <= 1, weights, torch.zeros_like(weights))
                weighted_sum = torch.sum(weights * samples, dim=dim)
                weight_sum = torch.sum(weights, dim=dim)
                biweight_mean = weighted_sum / weight_sum
                return biweight_mean

            biweight_mean = tukey_biweight(samples, dim=1, c=5)

            final_sample = samples_median
            mae_current = (
                torch.abs((final_sample - c_target) * eval_points)
            ) * scaler
            mse_current = (
                ((final_sample - c_target) * eval_points) ** 2
            ) * (scaler ** 2)
            mre_current = (
                torch.abs(((final_sample * scaler) - (c_target * scaler))) / ((torch.abs(c_target) * scaler) + mean_scaler + 1e-8)
            ) * eval_points

            self.total_mae += mae_current.sum().item()
            self.total_mse += mse_current.sum().item()
            self.total_mre += mre_current.sum().item()
            self.evalpoints_total += eval_points.sum().item()

         
            # 根据MRE创建mask
            # threshold = 0.005  # 设定MRE的阈值
            # small_mre_mask = (mre_current <= threshold).int().permute(0,2,1)  # 小于等于阈值的位置设为1，其余为0
  
         
            # print(cond_mask.shape)
            # print(small_mre_mask.shape)
            # batch_mask = cond_mask.int() | (1 - small_mre_mask)  # 如果MRE小于等于阈值，则mask置为0，否则保留eval_points的值
            # batch_mask[observed_mask.permute(0,2,1)==0] = 0
            # # print("cond_mask")
            # # print(cond_mask)
            # # print("batch_mask")
            # # print(batch_mask)
            # #print(cond_mask<=batch_mask)
            # # 单独保存当前batch的mask
            # save_path = f"/home/duanlei/data/AccPriSTI/mask_saved/small_mre_masks_batch_{self.cnt}.pt"
            # torch.save(batch_mask.detach().cpu(), save_path)
            self.cnt += 1  # 增加计数器以确保每个batch有唯一的文件名


    def on_test_epoch_end(self):
        print(self.evalpoints_total)
        MAE = self.total_mae / self.evalpoints_total
        MSE = self.total_mse / self.evalpoints_total
        MRE = self.total_mre / self.evalpoints_total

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

        print(f"Test Set Average MAE: {MAE}")
        print(f"Test Set Average MSE: {MSE}")
        print(f"Test Set Average MRE: {MRE}")
        #print(f"Test Set Average of Small MRE: {avg_small_mre}")  # 打印较小MRE的平均值
        

    

         
        

 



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
    
    def DDIMimpute(self, observed_data, cond_mask, side_info, n_samples,itp_info,eta):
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
        
        if DDIM_seq2 is not None:
            pass
        else:
            DDIM_seq2 = DDIM_seq1[1:]
            DDIM_seq2.append(0)
        

        B, K, L = observed_data.shape

        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)


        for i in range(n_samples):     
            current_sample = torch.randn_like(observed_data)

            for s in range(0,len(DDIM_seq1)):
                t = DDIM_seq1[s]
                t_minus1 = DDIM_seq2[s]
                diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                predicted = self.generator.diffmodel(diff_input,torch.tensor(t).to(self.device), side_info, itp_info,cond_mask)   
                X0_t = (current_sample-predicted*((1-self.generator.alpha_torch[t])**0.5))/(self.generator.alpha_torch[t]**0.5)
                ### eta 暂时取0
                # if t_minus1 > 0:
                c1 = (
                        eta * ((1-(self.generator.alpha_torch[t]/self.generator.alpha_torch[t_minus1]))*((1-self.generator.alpha_torch[t_minus1])/(1-self.generator.alpha_torch[t])))**0.5
                )
                eta_star = (1 - self.generator.alpha_torch[t_minus1])**0.5/((1-(self.generator.alpha_torch[t]/self.generator.alpha_torch[t_minus1]))*((1-self.generator.alpha_torch[t_minus1])/(1-self.generator.alpha_torch[t])))**0.5
                #print(eta_star)
                c2 = ((1 - self.generator.alpha_torch[t_minus1]) - c1**2)**0.5
                #current_sample = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted + c1*torch.randn_like(current_sample)
                #really important
                if t_minus1 > 10 :
                    current_sample = (self.generator.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted + c1*torch.randn_like(current_sample)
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
        for t in range(1,100):
            alpha_t = self.generator.alpha_torch[t]
            beta_t = 1 - alpha_t
            coeff = alpha_t/beta_t
            print(f"{t}:{coeff}")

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
    