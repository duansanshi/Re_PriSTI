import numpy as np
import torch
import torch.nn as nn
from diff_models import Guide_diff


class PriSTI(nn.Module):
    def __init__(self, target_dim, seq_len, config, device):
        super().__init__()
        self.device = device
        self.target_dim = target_dim
        self.seq_len = seq_len

        self.emb_time_dim = config["model"]["timeemb"]
        self.emb_feature_dim = config["model"]["featureemb"]
        self.is_unconditional = config["model"]["is_unconditional"]
        self.target_strategy = config["model"]["target_strategy"]
        self.use_guide = config["model"]["use_guide"]

        self.cde_output_channels = config["diffusion"]["channels"]
        self.emb_total_dim = self.emb_time_dim + self.emb_feature_dim
        self.embed_layer = nn.Embedding(
            num_embeddings=self.target_dim, embedding_dim=self.emb_feature_dim
        )
        

        config_diff = config["diffusion"]
        config_diff["side_dim"] = self.emb_total_dim
        config_diff["device"] = device
        self.device = device

        if self.use_guide:
            input_dim = 2
        else:
            input_dim = 1
        self.diffmodel = Guide_diff(config_diff, input_dim, target_dim, self.use_guide)

        # parameters for diffusion models
        self.num_steps = config_diff["num_steps"]
        if config_diff["schedule"] == "quad":
            self.beta = np.linspace(
                config_diff["beta_start"] ** 0.5, config_diff["beta_end"] ** 0.5, self.num_steps
            ) ** 2
        elif config_diff["schedule"] == "linear":
            self.beta = np.linspace(
                config_diff["beta_start"], config_diff["beta_end"], self.num_steps
            )

        self.alpha_hat = 1 - self.beta
        self.alpha = np.cumprod(self.alpha_hat)
        self.alpha_torch = torch.tensor(self.alpha).float().to(self.device).unsqueeze(1).unsqueeze(1)

    def time_embedding(self, pos, d_model=128):
        pe = torch.zeros(pos.shape[0], pos.shape[1], d_model).to(self.device)
        position = pos.unsqueeze(2)
        div_term = 1 / torch.pow(
            10000.0, torch.arange(0, d_model, 2).to(self.device) / d_model
        )
        pe[:, :, 0::2] = torch.sin(position * div_term)
        pe[:, :, 1::2] = torch.cos(position * div_term)
        return pe

    def get_side_info(self, observed_tp, cond_mask):
        B, K, L = cond_mask.shape

        time_embed = self.time_embedding(observed_tp, self.emb_time_dim)  # (B,L,emb)
        time_embed = time_embed.unsqueeze(2).expand(-1, -1, K, -1)
        feature_embed = self.embed_layer(
            torch.arange(self.target_dim).to(self.device)
        )  # (K,emb)
        feature_embed = feature_embed.unsqueeze(0).unsqueeze(0).expand(B, L, -1, -1)
        side_info = torch.cat([time_embed, feature_embed], dim=-1)  # (B,L,K,*)
        side_info = side_info.permute(0, 3, 2, 1)  # (B,*,K,L)
        return side_info

    def calc_loss_valid(
        self, observed_data, cond_mask, observed_mask, side_info, itp_info, is_train
    ):
        loss_sum = 0
        for t in range(self.num_steps):  # calculate loss for all t
        #for t in [99]:  # calculate loss for all t
            loss = self.calc_loss(
                observed_data, cond_mask, observed_mask, side_info, itp_info, is_train, set_t=t
            )
            loss_sum += loss.detach()
        return loss_sum / self.num_steps

    # def calc_loss(
    #     self, observed_data, cond_mask, observed_mask, side_info, itp_info, is_train, set_t=-1
    # ):
    #     B, K, L = observed_data.shape
    #     #t_list = torch.tensor([99,79,59,49,39,29,19,9])
    #     #t_list = torch.tensor([99])
    #     if is_train != 1:  # for validation
    #         t = (torch.ones(B) * set_t).long().to(self.device)
    #     else:
    #         t = torch.randint(0, self.num_steps, [B]).to(self.device)
    #         #t = t_list[torch.randint(0, len(t_list), [B])].to(self.device)
    #     current_alpha = self.alpha_torch[t]  # (B,1,1)
    #     noise = torch.randn_like(observed_data)
    #     noisy_data = (current_alpha ** 0.5) * observed_data + (1.0 - current_alpha) ** 0.5 * noise
    #     total_input = self.set_input_to_diffmodel(noisy_data, observed_data, cond_mask)
    #     if not self.use_guide:
    #         itp_info = cond_mask * observed_data
    #     predicted = self.diffmodel(total_input, t, side_info, itp_info, cond_mask)

    #     target_mask = observed_mask - cond_mask
    #     #scale = 1-self.alpha_torch[t]
    #     residual = (noise - predicted) * target_mask
    #     #residual = residual*scale   
    #     num_eval = target_mask.sum()
    #     loss = (residual ** 2).sum() / (num_eval if num_eval > 0 else 1)
    #     return loss

    def calc_loss(
        self, observed_data, cond_mask, observed_mask, side_info, itp_info, is_train, set_t=-1
    ):
        B, K, L = observed_data.shape
        if is_train != 1:  # for validation
            t = (torch.ones(B) * set_t).long().to(self.device)
        else:
            t = torch.randint(0, self.num_steps, [B]).to(self.device)
        current_alpha = self.alpha_torch[t]  # (B,1,1)
        
        # Generate noise and create noisy data
        noise = torch.randn_like(observed_data)
        noisy_data = (current_alpha ** 0.5) * observed_data + (1.0 - current_alpha) ** 0.5 * noise
        
        # Prepare input for the diffusion model
        total_input = self.set_input_to_diffmodel(noisy_data, observed_data, cond_mask)
        
        if not self.use_guide:
            itp_info = cond_mask * observed_data
        
        # Predict x0 instead of noise
        predicted_x0 = self.diffmodel(total_input, t, side_info, itp_info, cond_mask)
        
        # Calculate the residual and loss for x0
        target_mask = observed_mask - cond_mask
        residual = torch.abs(observed_data - predicted_x0) * target_mask
        num_eval = target_mask.sum()
        #loss = (residual ** 2).sum() / (num_eval if num_eval > 0 else 1)

        # 定义阈值和放大因子
        theta = 0.5  # 示例阈值，可根据数据调整
        alpha = 0.5  # 示例放大因子，对超过阈值的误差放大两倍

        abs_errors = torch.abs(observed_data - predicted_x0) * target_mask

        # 创建超过阈值的掩码
        threshold_mask = (abs_errors > theta).float()

        # 调整误差：对超过阈值的部分应用放大因子
        adjusted_errors = abs_errors * (1 + (alpha - 1) * threshold_mask)

        # 计算损失
        loss = adjusted_errors.sum() / target_mask.sum() if target_mask.sum() > 0 else torch.tensor(1.0, device=observed_data.device)
        
        return loss


    def set_input_to_diffmodel(self, noisy_data, observed_data, cond_mask):
        if self.is_unconditional == True:
            total_input = noisy_data.unsqueeze(1)
        else:
            if not self.use_guide:
                cond_obs = (cond_mask * observed_data).unsqueeze(1)
                noisy_target = ((1 - cond_mask) * noisy_data).unsqueeze(1)
                total_input = torch.cat([cond_obs, noisy_target], dim=1)
            else:
                total_input = ((1 - cond_mask) * noisy_data).unsqueeze(1)
                
        
        return total_input

    # def impute(self, observed_data, cond_mask, side_info, n_samples, itp_info):
    #     B, K, L = observed_data.shape

    #     imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)

    #     for i in range(n_samples):
    #         # generate noisy observation for unconditional model
    #         if self.is_unconditional == True:
    #             noisy_obs = observed_data
    #             noisy_cond_history = []
    #             for t in range(self.num_steps):
    #                 noise = torch.randn_like(noisy_obs)
    #                 noisy_obs = (self.alpha_hat[t] ** 0.5) * noisy_obs + self.beta[t] ** 0.5 * noise
    #                 noisy_cond_history.append(noisy_obs * cond_mask)

    #         current_sample = torch.randn_like(observed_data)

    #         for t in range(self.num_steps - 1, -1, -1):
    #             if self.is_unconditional == True:
    #                 diff_input = cond_mask * noisy_cond_history[t] + (1.0 - cond_mask) * current_sample
    #                 diff_input = diff_input.unsqueeze(1)  # (B,1,K,L)
    #             else:
    #                 if not self.use_guide:
    #                     cond_obs = (cond_mask * observed_data).unsqueeze(1)
    #                     noisy_target = ((1 - cond_mask) * current_sample).unsqueeze(1)
    #                     diff_input = torch.cat([cond_obs, noisy_target], dim=1)  # (B,2,K,L)
    #                 else:
    #                     diff_input = ((1 - cond_mask) * current_sample).unsqueeze(1)  # (B,1,K,L)
    #             predicted = self.diffmodel(diff_input, torch.tensor([t]).to(self.device), side_info,  itp_info, cond_mask)

    #             coeff1 = 1 / self.alpha_hat[t] ** 0.5
    #             coeff2 = (1 - self.alpha_hat[t]) / (1 - self.alpha[t]) ** 0.5
    #             current_sample = coeff1 * (current_sample - coeff2 * predicted)

    #             if t > 0:
    #                 noise = torch.randn_like(current_sample)
    #                 sigma = (
    #                     (1.0 - self.alpha[t - 1]) / (1.0 - self.alpha[t]) * self.beta[t]
    #                 ) ** 0.5
    #                 current_sample += sigma * noise

    #         imputed_samples[:, i] = current_sample.detach()
    #     return imputed_samples
    def DDIMimpute(self, observed_data, cond_mask, side_info, n_samples,itp_info,eta=1,observed_mask=None):

        # #先密集后疏松
        DDIM_seq1 = [99, 77, 48, 35, 34, 28, 7]
        #DDIM_seq1 = [49, 42, 41, 10]
        DDIM_seq2 = DDIM_seq1[1:]
        DDIM_seq2.append(0)
    
        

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
                    X0_t =  (current_sample-predicted*((1-self.alpha_torch[t])**0.5))/(self.alpha_torch[t]**0.5)
                else:
                    diff_input = ((1-cond_mask)*current_sample).unsqueeze(1) #(B,1,K,L)
                    predicted = self.diffmodel(diff_input,torch.tensor(t).to(self.device), side_info, itp_info,cond_mask)  
                    X0_t = (current_sample-predicted*((1-self.alpha_torch[t])**0.5))/(self.alpha_torch[t]**0.5)
                ### eta 暂时取0
                # if t_minus1 > 0:
                eta_star = (1 - self.alpha_torch[t_minus1])**0.5/((1-(self.alpha_torch[t]/self.alpha_torch[t_minus1]))*((1-self.alpha_torch[t_minus1])/(1-self.alpha_torch[t])))**0.5
                eta = eta_star*scale[s]
                c1 = (
                        eta * ((1-(self.alpha_torch[t]/self.alpha_torch[t_minus1]))*((1-self.alpha_torch[t_minus1])/(1-self.alpha_torch[t])))**0.5
                )
                c2 = max(0,((1 - self.alpha_torch[t_minus1]) - c1**2)**0.5)
                noise = torch.randn_like(current_sample)
                x_tminus1 = (self.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted + c1*noise
                c2 = (1 - self.alpha_torch[t_minus1])**0.5
                # x_tminus1_eta0 = (self.alpha_torch[t_minus1]**0.5)*X0_t  + c2*predicted
                # eval_mask = observed_mask-cond_mask
                # print(f"第{t_minus1}步随机误差:",((x_tminus1-observed_data)**2*eval_mask).sum()/eval_mask.sum())
                # print(f"第{t_minus1}步确定误差:",((x_tminus1_eta0-observed_data)**2*eval_mask).sum()/eval_mask.sum())
                #really important
                #current_sample = x_tminus1
                if t_minus1 > 25 :
                    current_sample = x_tminus1
                # else:
                #     c2 = ((1 - self.alpha_torch[t_minus1]) - c1**2)**0.5
                #     current_sample = (self.alpha_torch[t_minus1]**0.5)*X0_t + c2*predicted
                else :
                    current_sample = X0_t
            imputed_samples[:, i] = current_sample.detach()
        return imputed_samples
        
    def impute(self, observed_data, cond_mask, side_info, n_samples, itp_info):
        B, K, L = observed_data.shape

        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)

        for i in range(n_samples):
            # generate noisy observation for unconditional model
            if self.is_unconditional == True:
                noisy_obs = observed_data
                noisy_cond_history = []
                for t in range(self.num_steps):
                    noise = torch.randn_like(noisy_obs)
                    noisy_obs = (self.alpha_hat[t] ** 0.5) * noisy_obs + self.beta[t] ** 0.5 * noise
                    noisy_cond_history.append(noisy_obs * cond_mask)

            current_sample = torch.randn_like(observed_data)

            for t in range(self.num_steps - 1, -1, -1):
                if self.is_unconditional == True:
                    diff_input = cond_mask * noisy_cond_history[t] + (1.0 - cond_mask) * current_sample
                    diff_input = diff_input.unsqueeze(1)  # (B,1,K,L)
                else:
                    if not self.use_guide:
                        cond_obs = (cond_mask * observed_data).unsqueeze(1)
                        noisy_target = ((1 - cond_mask) * current_sample).unsqueeze(1)
                        diff_input = torch.cat([cond_obs, noisy_target], dim=1)  # (B,2,K,L)
                    else:
                        diff_input = ((1 - cond_mask) * current_sample).unsqueeze(1)  # (B,1,K,L)

                predicted_x0 = self.diffmodel(diff_input,torch.tensor([t]).to(self.device), side_info,  itp_info, cond_mask)
                
                
                if t > 0 :
                    coeff1 = (self.alpha_hat[t]**0.5*(1.0-self.alpha[t-1]))/(1.0-self.alpha[t])
                    coeff2 = (self.alpha[t-1]**0.5*(1.0-self.alpha_hat[t]))/(1.0-self.alpha[t])
                    current_sample = coeff1*current_sample + coeff2*predicted_x0
                else:
                    current_sample = predicted_x0

                if t > 0:
                    noise = torch.randn_like(current_sample)
                    sigma = (
                        (1.0 - self.alpha[t - 1]) / (1.0 - self.alpha[t]) * self.beta[t]
                    ) ** 0.5
                    current_sample += sigma * noise

            imputed_samples[:, i] = current_sample.detach()
        return imputed_samples

    def forward(self, batch, is_train=1):
        (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            _,
            coeffs,
            cond_mask,
        ) = self.process_data(batch)

        side_info = self.get_side_info(observed_tp, cond_mask)
        itp_info = None
        if self.use_guide:
            itp_info = coeffs.unsqueeze(1)

        loss_func = self.calc_loss if is_train == 1 else self.calc_loss_valid
        output = loss_func(observed_data, cond_mask, observed_mask, side_info, itp_info, is_train)
        return output

    def evaluate(self, batch, n_samples):
        (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            _,
            cut_length,
            coeffs,
            _,
        ) = self.process_data(batch)

        with torch.no_grad():
            cond_mask = gt_mask
            target_mask = observed_mask - cond_mask

            side_info = self.get_side_info(observed_tp, cond_mask)
            itp_info = None
            if self.use_guide:
                itp_info = coeffs.unsqueeze(1)

            samples = self.impute(observed_data, cond_mask, side_info, n_samples, itp_info)
            #samples = self.DDIMimpute(observed_data, cond_mask, side_info, n_samples, itp_info)

            for i in range(len(cut_length)):  # to avoid double evaluation
                target_mask[i, ..., 0 : cut_length[i].item()] = 0
        return samples, observed_data, target_mask, observed_mask, observed_tp,coeffs


class PriSTI_aqi36(PriSTI):
    def __init__(self, config, device, target_dim=36, seq_len=36):
        super(PriSTI_aqi36, self).__init__(target_dim, seq_len, config, device)
        self.config = config

    def process_data(self, batch):
        observed_data = batch["observed_data"].to(self.device).float()
        observed_mask = batch["observed_mask"].to(self.device).float()
        observed_tp = batch["timepoints"].to(self.device).float()
        gt_mask = batch["gt_mask"].to(self.device).float()
        cut_length = batch["cut_length"].to(self.device).long()
        for_pattern_mask = batch["hist_mask"].to(self.device).float()
        coeffs = None
        if self.config['model']['use_guide']:
            coeffs = batch["coeffs"].to(self.device).float()
        cond_mask = batch["cond_mask"].to(self.device).float()

        observed_data = observed_data.permute(0, 2, 1)  # [B, K, L]
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)
        for_pattern_mask = for_pattern_mask.permute(0, 2, 1)
        cond_mask = cond_mask.permute(0, 2, 1)

        if self.config['model']['use_guide']:
            coeffs = coeffs.permute(0, 2, 1)

        return (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            cut_length,
            coeffs,
            cond_mask,
        )
 


class PriSTI_MetrLA(PriSTI):
    def __init__(self, config, device, target_dim=207, seq_len=24):
        super(PriSTI_MetrLA, self).__init__(target_dim, seq_len, config, device)
        self.config = config

    def process_data(self, batch):
        observed_data = batch["observed_data"].to(self.device).float()
        observed_mask = batch["observed_mask"].to(self.device).float()
        observed_tp = batch["timepoints"].to(self.device).float()
        gt_mask = batch["gt_mask"].to(self.device).float()
        cut_length = batch["cut_length"].to(self.device).long()
        coeffs = None
        if self.config['model']['use_guide']:
            coeffs = batch["coeffs"].to(self.device).float()
        cond_mask = batch["cond_mask"].to(self.device).float()

        observed_data = observed_data.permute(0, 2, 1)  # [B, K, L]
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)
        cond_mask = cond_mask.permute(0, 2, 1)
        for_pattern_mask = observed_mask

        if self.config['model']['use_guide']:
            coeffs = coeffs.permute(0, 2, 1)

        return (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            cut_length,
            coeffs,
            cond_mask,
        )


class PriSTI_PemsBAY(PriSTI):
    def __init__(self, config, device, target_dim=325, seq_len=24):
        super(PriSTI_PemsBAY, self).__init__(target_dim, seq_len, config, device)
        self.config = config

    def process_data(self, batch):
        observed_data = batch["observed_data"].to(self.device).float()
        observed_mask = batch["observed_mask"].to(self.device).float()
        observed_tp = batch["timepoints"].to(self.device).float()
        gt_mask = batch["gt_mask"].to(self.device).float()
        cut_length = batch["cut_length"].to(self.device).long()
        coeffs = None
        if self.config['model']['use_guide']:
            coeffs = batch["coeffs"].to(self.device).float()
        cond_mask = batch["cond_mask"].to(self.device).float()

        observed_data = observed_data.permute(0, 2, 1)  # [B, K, L]
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)
        cond_mask = cond_mask.permute(0, 2, 1)
        for_pattern_mask = observed_mask

        if self.config['model']['use_guide']:
            coeffs = coeffs.permute(0, 2, 1)

        return (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            cut_length,
            coeffs,
            cond_mask,
        )


class PriSTI_Pems08(PriSTI):
    def __init__(self, config, device, target_dim=170, seq_len=24):
        super(PriSTI_Pems08, self).__init__(target_dim, seq_len, config, device)
        self.config = config

    def process_data(self, batch):
        observed_data = batch["observed_data"].to(self.device).float()
        observed_mask = batch["observed_mask"].to(self.device).float()
        observed_tp = batch["timepoints"].to(self.device).float()
        gt_mask = batch["gt_mask"].to(self.device).float()
        cut_length = batch["cut_length"].to(self.device).long()
        coeffs = None
        if self.config['model']['use_guide']:
            coeffs = batch["coeffs"].to(self.device).float()
        cond_mask = batch["cond_mask"].to(self.device).float()

        observed_data = observed_data.permute(0, 2, 1)  # [B, K, L]
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)
        cond_mask = cond_mask.permute(0, 2, 1)
        for_pattern_mask = observed_mask

        if self.config['model']['use_guide']:
            coeffs = coeffs.permute(0, 2, 1)

        return (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            cut_length,
            coeffs,
            cond_mask,
        )


class PriSTI_Pems04(PriSTI):
    def __init__(self, config, device, target_dim=307, seq_len=24):
        super(PriSTI_Pems04, self).__init__(target_dim, seq_len, config, device)
        self.config = config

    def process_data(self, batch):
        observed_data = batch["observed_data"].to(self.device).float()
        observed_mask = batch["observed_mask"].to(self.device).float()
        observed_tp = batch["timepoints"].to(self.device).float()
        gt_mask = batch["gt_mask"].to(self.device).float()
        cut_length = batch["cut_length"].to(self.device).long()
        coeffs = None
        if self.config['model']['use_guide']:
            coeffs = batch["coeffs"].to(self.device).float()
        cond_mask = batch["cond_mask"].to(self.device).float()

        observed_data = observed_data.permute(0, 2, 1)  # [B, K, L]
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)
        cond_mask = cond_mask.permute(0, 2, 1)
        for_pattern_mask = observed_mask

        if self.config['model']['use_guide']:
            coeffs = coeffs.permute(0, 2, 1)

        return (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            cut_length,
            coeffs,
            cond_mask,
        )
    

class PriSTI_Weather(PriSTI):
    def __init__(self, config, device, target_dim=21, seq_len=24):
        super(PriSTI_Weather, self).__init__(target_dim, seq_len, config, device)
        self.config = config

    def process_data(self, batch):
        observed_data = batch["observed_data"].to(self.device).float()
        observed_mask = batch["observed_mask"].to(self.device).float()
        observed_tp = batch["timepoints"].to(self.device).float()
        gt_mask = batch["gt_mask"].to(self.device).float()
        cut_length = batch["cut_length"].to(self.device).long()
        coeffs = None
        if self.config['model']['use_guide']:
            coeffs = batch["coeffs"].to(self.device).float()
        cond_mask = batch["cond_mask"].to(self.device).float()

        observed_data = observed_data.permute(0, 2, 1)  # [B, K, L]
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)
        cond_mask = cond_mask.permute(0, 2, 1)
        for_pattern_mask = observed_mask

        if self.config['model']['use_guide']:
            coeffs = coeffs.permute(0, 2, 1)

        return (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            cut_length,
            coeffs,
            cond_mask,
        )

class PriSTI_ETTm2(PriSTI):
    def __init__(self, config, device, target_dim=7, seq_len=24):
        super(PriSTI_ETTm2, self).__init__(target_dim, seq_len, config, device)
        self.config = config

    def process_data(self, batch):
        observed_data = batch["observed_data"].to(self.device).float()
        observed_mask = batch["observed_mask"].to(self.device).float()
        observed_tp = batch["timepoints"].to(self.device).float()
        gt_mask = batch["gt_mask"].to(self.device).float()
        cut_length = batch["cut_length"].to(self.device).long()
        coeffs = None
        if self.config['model']['use_guide']:
            coeffs = batch["coeffs"].to(self.device).float()
        cond_mask = batch["cond_mask"].to(self.device).float()

        observed_data = observed_data.permute(0, 2, 1)  # [B, K, L]
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)
        cond_mask = cond_mask.permute(0, 2, 1)
        for_pattern_mask = observed_mask

        if self.config['model']['use_guide']:
            coeffs = coeffs.permute(0, 2, 1)

        return (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            cut_length,
            coeffs,
            cond_mask,
        )
    
class PriSTI_ExchangeRate(PriSTI):
    def __init__(self, config, device, target_dim=8, seq_len=24):
        super(PriSTI_ExchangeRate, self).__init__(target_dim, seq_len, config, device)
        self.config = config

    def process_data(self, batch):
        observed_data = batch["observed_data"].to(self.device).float()
        observed_mask = batch["observed_mask"].to(self.device).float()
        observed_tp = batch["timepoints"].to(self.device).float()
        gt_mask = batch["gt_mask"].to(self.device).float()
        cut_length = batch["cut_length"].to(self.device).long()
        coeffs = None
        if self.config['model']['use_guide']:
            coeffs = batch["coeffs"].to(self.device).float()
        cond_mask = batch["cond_mask"].to(self.device).float()

        observed_data = observed_data.permute(0, 2, 1)  # [B, K, L]
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)
        cond_mask = cond_mask.permute(0, 2, 1)
        for_pattern_mask = observed_mask

        if self.config['model']['use_guide']:
            coeffs = coeffs.permute(0, 2, 1)

        return (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            cut_length,
            coeffs,
            cond_mask,
        )