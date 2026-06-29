import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FastSTIConfig:
    """
    采样器配置。

    说明：
    1. 按论文，训练扩散步数 T=50；加速采样步数 Tacc=6；训练 beta 使用 quadratic，
       beta_start=1e-4, beta_end=0.2；加速方差表 xi=[1e-4, 1e-3, 0.2, 0.3, 0.5, 0.9]。
    2. 这里内部统一使用 alpha_bar[0]=1.0 (干净数据), alpha_bar[T] 为最噪状态。
    3. 若你的原始模型把时间步编码为 [0, T-1] 而不是 [0, T]，请把 time_shift_for_model 设为 -1，
       并确保连续时间 embedding 的插值补丁已经打上。
    """

    train_steps: int = 50
    beta_start: float = 1e-4
    beta_end: float = 0.2
    beta_schedule: str = "quadratic"
    accel_xi: Sequence[float] = (1e-4, 1e-3, 0.2, 0.3, 0.5, 0.9)
    order2_bootstrap_steps: int = 2
    order4_bootstrap_steps: int = 3
    eps: float = 1e-12
    time_shift_for_model: float = 0.0
    project_observed_each_step: bool = True
    model_input_mode: str = "merge"  # "merge" or "target_only"


class FastSTIReferenceSampler:
    """
    FastSTI/FastSTI-2/FastSTI-4 参考采样器。

    你需要提供一个已经训练好的噪声预测网络 self.model，接口默认为：
        eps = model(diff_input, time_tensor, side_info, itp_info, cond_mask)

    其中：
    - diff_input: (B, 1, K, L)
    - time_tensor: (B,)
    - side_info / itp_info / cond_mask 与你当前工程保持一致

    注意：
    1. accelerated=True 时，严格按照论文的 schedule alignment 思路构造 6 步采样时间。
    2. 为了支持论文里的浮点对齐时间 tc，网络的 diffusion embedding 需要支持连续时间。
       文末提供了 patch_continuous_diffusion_embedding() 可直接修改 PriSTI/CSDI 风格的 embedding。
    3. 这里的 history 保存的是“每个已完成 step 的有效梯度估计 e_hat”，
       这样与 PNDM/PLMS 的工程实现保持一致，也和论文的返回值写法一致。
    """

    def __init__(self, model: nn.Module, device: torch.device | str, cfg: Optional[FastSTIConfig] = None):
        self.model = model
        self.device = torch.device(device)
        self.cfg = cfg or FastSTIConfig()

        self.alpha_bar = self._build_train_alpha_bar().to(self.device)   # (T+1,)
        self.phi_bar = self._build_accel_alpha_bar().to(self.device)     # (Tacc+1,)
        self.accel_times = self._build_aligned_times().to(self.device)   # (Tacc+1,), in [0, T]

    # ------------------------------------------------------------------
    # schedule helpers
    # ------------------------------------------------------------------
    def _build_train_alpha_bar(self) -> torch.Tensor:
        T = self.cfg.train_steps
        if self.cfg.beta_schedule.lower() == "quadratic":
            betas = torch.linspace(math.sqrt(self.cfg.beta_start), math.sqrt(self.cfg.beta_end), T) ** 2
        elif self.cfg.beta_schedule.lower() == "linear":
            betas = torch.linspace(self.cfg.beta_start, self.cfg.beta_end, T)
        elif self.cfg.beta_schedule.lower() == "cosine":
            # 不是论文最优设定，只是留作 ablation / 兼容
            s = 0.008
            steps = torch.arange(T + 1, dtype=torch.float32)
            f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
            alpha_bar = f / f[0]
            return alpha_bar.clamp(min=self.cfg.eps, max=1.0)
        else:
            raise ValueError(f"Unsupported beta schedule: {self.cfg.beta_schedule}")

        alphas = 1.0 - betas
        alpha_bar = torch.cat([torch.ones(1), torch.cumprod(alphas, dim=0)], dim=0)  # len=T+1
        return alpha_bar.clamp(min=self.cfg.eps, max=1.0)

    def _build_accel_alpha_bar(self) -> torch.Tensor:
        xi = torch.tensor(self.cfg.accel_xi, dtype=torch.float32)
        phi = 1.0 - xi
        phi_bar = torch.cat([torch.ones(1), torch.cumprod(phi, dim=0)], dim=0)
        return phi_bar.clamp(min=self.cfg.eps, max=1.0)

    def _build_aligned_times(self) -> torch.Tensor:
        """
        按论文 Eq.(12) 做 schedule alignment。

        返回：tau[c], c=0..Tacc
        - tau[0] = 0, 对应 clean endpoint
        - tau[Tacc] 是最噪的加速起点
        """
        sqrt_train = torch.sqrt(self.alpha_bar)  # (T+1,), 单调递减
        sqrt_acc = torch.sqrt(self.phi_bar)      # (Tacc+1,)
        T = self.cfg.train_steps
        Tacc = len(self.cfg.accel_xi)
        tau = torch.zeros(Tacc + 1, dtype=torch.float32)

        for c in range(1, Tacc + 1):
            target = sqrt_acc[c]

            if target >= sqrt_train[0]:
                tau[c] = 0.0
                continue
            if target <= sqrt_train[-1]:
                tau[c] = float(T)
                continue

            # 找到 t 使得 sqrt(alpha_bar[t]) >= target >= sqrt(alpha_bar[t+1])
            mask = (sqrt_train[:-1] >= target) & (target >= sqrt_train[1:])
            idx = int(torch.nonzero(mask, as_tuple=False)[0].item())
            denom = (sqrt_train[idx] - sqrt_train[idx + 1]).clamp(min=self.cfg.eps)
            frac = (sqrt_train[idx] - target) / denom
            tau[c] = float(idx) + float(frac)

        return tau.clamp(min=0.0, max=float(T))

    def _alpha_bar_at_train_time(self, t: torch.Tensor | float) -> torch.Tensor:
        """
        对连续训练时间 t in [0, T] 做 sqrt(alpha_bar) 线性插值，然后再平方。
        这样与论文的 schedule alignment 定义保持一致。
        """
        t = torch.as_tensor(t, device=self.device, dtype=torch.float32)
        t = t.clamp(0.0, float(self.cfg.train_steps))
        low = torch.floor(t).long()
        high = torch.ceil(t).long()
        w = t - low.float()

        sqrt_train = torch.sqrt(self.alpha_bar)
        sqrt_ab = (1.0 - w) * sqrt_train[low] + w * sqrt_train[high]
        return torch.clamp(sqrt_ab * sqrt_ab, min=self.cfg.eps, max=1.0)

    def get_sampling_times(self, accelerated: bool) -> torch.Tensor:
        if accelerated:
            return self.accel_times.clone()
        return torch.arange(0, self.cfg.train_steps + 1, device=self.device, dtype=torch.float32)

    # ------------------------------------------------------------------
    # model helpers
    # ------------------------------------------------------------------
    def _build_model_input(
        self,
        x_t: torch.Tensor,
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.cfg.model_input_mode == "merge":
            # 推荐：把观测位置直接拼回当前状态，更稳。
            cur = observed_data * cond_mask + x_t * (1.0 - cond_mask)
        elif self.cfg.model_input_mode == "target_only":
            # 若你的 backbone 内部已经显式使用 itp_info / cond_mask 注入条件信息，可用此模式。
            cur = x_t * (1.0 - cond_mask)
        else:
            raise ValueError(f"Unsupported model_input_mode: {self.cfg.model_input_mode}")
        return cur.unsqueeze(1)

    def _predict_eps(
        self,
        x_t: torch.Tensor,
        t_train: float | torch.Tensor,
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
        side_info: torch.Tensor,
        itp_info: torch.Tensor,
    ) -> torch.Tensor:
        B = x_t.shape[0]
        diff_input = self._build_model_input(x_t, observed_data, cond_mask)

        t_train = torch.as_tensor(t_train, device=self.device, dtype=torch.float32)
        if t_train.ndim == 0:
            t_train = torch.full((B,), float(t_train.item()), device=self.device, dtype=torch.float32)
        elif t_train.ndim == 1 and t_train.shape[0] == 1:
            t_train = t_train.repeat(B)
        elif t_train.ndim == 1 and t_train.shape[0] == B:
            pass
        else:
            raise ValueError(f"Unexpected timestep tensor shape: {tuple(t_train.shape)}")

        # 若你的原模型使用 0..T-1 索引，可以设置 time_shift_for_model=-1。
        model_t = t_train + float(self.cfg.time_shift_for_model)
        return self.model(diff_input, model_t, side_info, itp_info, cond_mask)

    def _project_observed(self, x: torch.Tensor, observed_data: torch.Tensor, cond_mask: torch.Tensor) -> torch.Tensor:
        if not self.cfg.project_observed_each_step:
            return x
        return observed_data * cond_mask + x * (1.0 - cond_mask)

    # ------------------------------------------------------------------
    # pseudo numerical transfer
    # ------------------------------------------------------------------
    def transfer(self, x_t: torch.Tensor, eps_hat: torch.Tensor, t_cur: float | torch.Tensor, t_next: float | torch.Tensor) -> torch.Tensor:
        """
        论文 Eq.(8):
            nu(x_t, eps_t, t, t-Δt)
        """
        ab_cur = self._alpha_bar_at_train_time(t_cur).view(-1, *([1] * (x_t.ndim - 1)))
        ab_next = self._alpha_bar_at_train_time(t_next).view(-1, *([1] * (x_t.ndim - 1)))

        sqrt_ab_cur = torch.sqrt(ab_cur)
        sqrt_ab_next = torch.sqrt(ab_next)
        denom = sqrt_ab_cur * (
            torch.sqrt((1.0 - ab_next) * ab_cur) + torch.sqrt((1.0 - ab_cur) * ab_next) + self.cfg.eps
        )
        coeff = (ab_next - ab_cur) / denom
        # 获取当前计算所在的设备
        device = x_t.device

        if not isinstance(sqrt_ab_next, torch.Tensor):
            sqrt_ab_next = torch.tensor(sqrt_ab_next, device=device)
            sqrt_ab_cur = torch.tensor(sqrt_ab_cur, device=device)
            coeff = torch.tensor(coeff, device=device)
        else:
            sqrt_ab_next = sqrt_ab_next.to(device)
            sqrt_ab_cur = sqrt_ab_cur.to(device)
            coeff = coeff.to(device)

        x_next = (sqrt_ab_next / sqrt_ab_cur) * x_t - coeff * eps_hat
        return x_next

    # ------------------------------------------------------------------
    # 2nd-order methods
    # ------------------------------------------------------------------
    @torch.no_grad()
    def ph2_step(
        self,
        x_t: torch.Tensor,
        t_cur: float,
        t_next: float,
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
        side_info: torch.Tensor,
        itp_info: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        e1 = self._predict_eps(x_t, t_cur, observed_data, cond_mask, side_info, itp_info)
        x1 = self.transfer(x_t, e1, t_cur, t_next)
        x1 = self._project_observed(x1, observed_data, cond_mask)
        e2 = self._predict_eps(x1, t_next, observed_data, cond_mask, side_info, itp_info)
        e_hat = 0.5 * (e1 + e2)
        x_next = self.transfer(x_t, e_hat, t_cur, t_next)
        x_next = self._project_observed(x_next, observed_data, cond_mask)
        return x_next, e_hat

    @torch.no_grad()
    def plms2_step(
        self,
        x_t: torch.Tensor,
        t_cur: float,
        t_next: float,
        e_hist: List[torch.Tensor],
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
        side_info: torch.Tensor,
        itp_info: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(e_hist) < 1:
            raise RuntimeError("PLMS2 需要至少 1 个历史梯度，请先用 PH2 bootstrap。")
        e_t = self._predict_eps(x_t, t_cur, observed_data, cond_mask, side_info, itp_info)
        e_hat = 0.5 * (3.0 * e_t - e_hist[-1])
        x_next = self.transfer(x_t, e_hat, t_cur, t_next)
        x_next = self._project_observed(x_next, observed_data, cond_mask)
        return x_next, e_hat

    # ------------------------------------------------------------------
    # 4th-order methods
    # ------------------------------------------------------------------
    @torch.no_grad()
    def prk4_step(
        self,
        x_t: torch.Tensor,
        t_cur: float,
        t_next: float,
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
        side_info: torch.Tensor,
        itp_info: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t_mid = 0.5 * (float(t_cur) + float(t_next))

        e1 = self._predict_eps(x_t, t_cur, observed_data, cond_mask, side_info, itp_info)
        x1 = self.transfer(x_t, e1, t_cur, t_mid)
        x1 = self._project_observed(x1, observed_data, cond_mask)

        e2 = self._predict_eps(x1, t_mid, observed_data, cond_mask, side_info, itp_info)
        x2 = self.transfer(x_t, e2, t_cur, t_mid)
        x2 = self._project_observed(x2, observed_data, cond_mask)

        e3 = self._predict_eps(x2, t_mid, observed_data, cond_mask, side_info, itp_info)
        x3 = self.transfer(x_t, e3, t_cur, t_next)
        x3 = self._project_observed(x3, observed_data, cond_mask)

        e4 = self._predict_eps(x3, t_next, observed_data, cond_mask, side_info, itp_info)
        e_hat = (e1 + 2.0 * e2 + 2.0 * e3 + e4) / 6.0

        x_next = self.transfer(x_t, e_hat, t_cur, t_next)
        x_next = self._project_observed(x_next, observed_data, cond_mask)
        return x_next, e_hat

    @torch.no_grad()
    def plms4_step(
        self,
        x_t: torch.Tensor,
        t_cur: float,
        t_next: float,
        e_hist: List[torch.Tensor],
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
        side_info: torch.Tensor,
        itp_info: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(e_hist) < 3:
            raise RuntimeError("PLMS4 需要至少 3 个历史梯度，请先用 PRK4 bootstrap 3 步。")
        e_t = self._predict_eps(x_t, t_cur, observed_data, cond_mask, side_info, itp_info)
        e_hat = (55.0 * e_t - 59.0 * e_hist[-1] + 37.0 * e_hist[-2] - 9.0 * e_hist[-3]) / 24.0
        x_next = self.transfer(x_t, e_hat, t_cur, t_next)
        x_next = self._project_observed(x_next, observed_data, cond_mask)
        return x_next, e_hat

    # ------------------------------------------------------------------
    # public sampling APIs
    # ------------------------------------------------------------------
    @torch.no_grad()
    def sample_order2(
        self,
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
        side_info: torch.Tensor,
        n_samples: int,
        itp_info: torch.Tensor,
        accelerated: bool = True,
        x_init: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        FastSTI-2 参考实现。

        说明：
        - accelerated=True -> 用论文的 6 步对齐采样。
        - accelerated=False -> 用完整训练步数 T=50。
        - 按论文原文描述，默认使用 2 个 PH2 bootstrap；若你想更贴近最小历史需求，
          可把 cfg.order2_bootstrap_steps 改为 1。
        """
        B, K, L = observed_data.shape
        times = self.get_sampling_times(accelerated=accelerated)
        n_steps = len(times) - 1

        outputs = torch.zeros(B, n_samples, K, L, device=self.device)
        bootstrap_steps = min(self.cfg.order2_bootstrap_steps, n_steps)

        for s in range(n_samples):
            x_t = torch.randn_like(observed_data) if x_init is None else x_init.clone()
            x_t = self._project_observed(x_t, observed_data, cond_mask)
            e_hist: List[torch.Tensor] = []

            for i in range(n_steps, 0, -1):
                t_cur = float(times[i].item())
                t_next = float(times[i - 1].item())
                done_steps = n_steps - i

                if done_steps < bootstrap_steps:
                    x_t, e_hat = self.ph2_step(x_t, t_cur, t_next, observed_data, cond_mask, side_info, itp_info)
                else:
                    x_t, e_hat = self.plms2_step(x_t, t_cur, t_next, e_hist, observed_data, cond_mask, side_info, itp_info)

                e_hist.append(e_hat)
                if len(e_hist) > 1:
                    e_hist.pop(0)

            outputs[:, s] = self._project_observed(x_t, observed_data, cond_mask).detach()

        return outputs

    @torch.no_grad()
    def sample_order4(
        self,
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
        side_info: torch.Tensor,
        n_samples: int,
        itp_info: torch.Tensor,
        accelerated: bool = True,
        x_init: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        FastSTI-4 参考实现。

        对应论文 Algorithm 2 / 3：
        - 先用 3 个 PRK4 bootstrap
        - 再用 PLMS4 完成剩余步骤
        """
        B, K, L = observed_data.shape
        times = self.get_sampling_times(accelerated=accelerated)
        n_steps = len(times) - 1

        outputs = torch.zeros(B, n_samples, K, L, device=self.device)
        bootstrap_steps = min(self.cfg.order4_bootstrap_steps, n_steps)

        for s in range(n_samples):
            x_t = torch.randn_like(observed_data) if x_init is None else x_init.clone()
            x_t = self._project_observed(x_t, observed_data, cond_mask)
            e_hist: List[torch.Tensor] = []

            for i in range(n_steps, 0, -1):
                t_cur = float(times[i].item())
                t_next = float(times[i - 1].item())
                done_steps = n_steps - i

                if done_steps < bootstrap_steps:
                    x_t, e_hat = self.prk4_step(x_t, t_cur, t_next, observed_data, cond_mask, side_info, itp_info)
                else:
                    x_t, e_hat = self.plms4_step(x_t, t_cur, t_next, e_hist, observed_data, cond_mask, side_info, itp_info)

                e_hist.append(e_hat)
                if len(e_hist) > 3:
                    e_hist.pop(0)

            outputs[:, s] = self._project_observed(x_t, observed_data, cond_mask).detach()

        return outputs


# ----------------------------------------------------------------------
# 连续时间 embedding 补丁
# ----------------------------------------------------------------------

def patch_continuous_diffusion_embedding(embedding_module: nn.Module) -> None:
    """
    给 PriSTI/CSDI 常见的 DiffusionEmbedding 打一个最小补丁，使其支持浮点时间。

    期望 embedding_module 至少具有：
        - embedding: (num_steps, dim) 的查表 buffer / parameter
        - projection1
        - projection2

    打补丁后：
        - int 时间：保持原行为
        - float 时间：对 floor/ceil 的 embedding 做线性插值

    用法：
        patch_continuous_diffusion_embedding(model.diffusion_embedding)

    注意：
        如果你的模型不是这种结构，而是直接用 sinusoidal(t) + MLP，则通常天然支持 float，
        不需要这个补丁。
    """

    required = ["embedding", "projection1", "projection2"]
    for name in required:
        if not hasattr(embedding_module, name):
            raise AttributeError(f"embedding_module 缺少属性: {name}")

    emb_table = embedding_module.embedding
    max_step = emb_table.shape[0] - 1

    def _forward(diffusion_step: torch.Tensor) -> torch.Tensor:
        t = diffusion_step.to(emb_table.device)

        if t.dtype.is_floating_point:
            t = t.clamp(0.0, float(max_step))
            low = torch.floor(t).long()
            high = torch.ceil(t).long()
            w = (t - low.float()).unsqueeze(-1)
            x = (1.0 - w) * emb_table[low] + w * emb_table[high]
        else:
            t = t.long().clamp(0, max_step)
            x = emb_table[t]

        x = embedding_module.projection1(x)
        x = F.silu(x)
        x = embedding_module.projection2(x)
        x = F.silu(x)
        return x

    embedding_module.forward = _forward  # type: ignore[method-assign]


# ----------------------------------------------------------------------
# 你的旧实现里最容易踩坑的地方，给一个 checklist
# ----------------------------------------------------------------------

BUG_CHECKLIST = r'''
1) 论文训练步数是 T=50，不是 100；加速版本是 Tacc=6。
2) 加速不是手写 delta_t_list 跳步，而是用 xi=[1e-4,1e-3,0.2,0.3,0.5,0.9] 做 schedule alignment。
3) RK4 / PH2 / PLMS 都要支持浮点时间；否则 6 步对齐时会明显退化。
4) 你旧代码里 runge_kutta_fourth_order() 和 linear_multistep_fourth_order() 的 nu() 用了 x_t 而不是形参 x，
   这是实打实的 bug。
5) linear_multistep_second_order() 里把 delta_t 强行改成 -1，这会直接破坏加速版。
6) 传给模型的时间张量尽量做成 (B,) 而不是 (1,)。
7) 建议每一步都把观测位置投影回 observed_data，避免观测值漂移。
8) 若 backbone 只接受离散时间 embedding，请先打 patch_continuous_diffusion_embedding()。
'''


if __name__ == "__main__":
    print("faststi_reference_sampler.py written successfully")
    print(BUG_CHECKLIST)
