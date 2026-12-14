# %load utils/losses.py
# This source code is provided for the purposes of scientific reproducibility
# under the following limited license from Element AI Inc. The code is an
# implementation of the N-BEATS model (Oreshkin et al., N-BEATS: Neural basis
# expansion analysis for interpretable time series forecasting,
# https://arxiv.org/abs/1905.10437). The copyright to the source code is
# licensed under the Creative Commons - Attribution-NonCommercial 4.0
# International license (CC BY-NC 4.0):
# https://creativecommons.org/licenses/by-nc/4.0/.  Any commercial use (whether
# for the benefit of third parties or internally in production) requires an
# explicit license. The subject-matter of the N-BEATS model and associated
# materials are the property of Element AI Inc. and may be subject to patent
# protection. No license to patents is granted hereunder (whether express or
# implied). Copyright © 2020 Element AI Inc. All rights reserved.

"""
Loss functions for Pytorch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pdb
import math


def divide_no_nan(a, b):
    """
    a/b where the resulted NaN or Inf are replaced by 0.
    """
    result = a / b
    result[result != result] = .0
    result[result == np.inf] = .0
    return result


class mape_loss(nn.Module):
    def __init__(self):
        super(mape_loss, self).__init__()

    def forward(self, insample: torch.Tensor, freq: int,
                forecast: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.float:
        """
        MAPE loss as defined in: https://en.wikipedia.org/wiki/Mean_absolute_percentage_error

        :param forecast: Forecast values. Shape: batch, time
        :param target: Target values. Shape: batch, time
        :param mask: 0/1 mask. Shape: batch, time
        :return: Loss value
        """
        weights = divide_no_nan(mask, target)
        return torch.mean(torch.abs((forecast - target) * weights))


class smape_loss(nn.Module):
    def __init__(self):
        super(smape_loss, self).__init__()

    def forward(self, insample: torch.Tensor, freq: int,
                forecast: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.float:
        """
        sMAPE loss as defined in https://robjhyndman.com/hyndsight/smape/ (Makridakis 1993)

        :param forecast: Forecast values. Shape: batch, time
        :param target: Target values. Shape: batch, time
        :param mask: 0/1 mask. Shape: batch, time
        :return: Loss value
        """
        return 200 * torch.mean(divide_no_nan(t.abs(forecast - target),
                                          torch.abs(forecast.data) + torch.abs(target.data)) * mask)


class mase_loss(nn.Module):
    def __init__(self):
        super(mase_loss, self).__init__()

    def forward(self, insample: torch.Tensor, freq: int,
                forecast: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.float:
        """
        MASE loss as defined in "Scaled Errors" https://robjhyndman.com/papers/mase.pdf

        :param insample: Insample values. Shape: batch, time_i
        :param freq: Frequency value
        :param forecast: Forecast values. Shape: batch, time_o
        :param target: Target values. Shape: batch, time_o
        :param mask: 0/1 mask. Shape: batch, time_o
        :return: Loss value
        """
        masep = torch.mean(t.abs(insample[:, freq:] - insample[:, :-freq]), dim=1)
        masked_masep_inv = divide_no_nan(mask, masep[:, None])
        return torch.mean(t.abs(target - forecast) * masked_masep_inv)

# Ekperimen UP Loss
class UPLoss(nn.Module):
    """
    Unpredictability Perception Loss (UP Loss)
    Menggabungkan Temporal Weighting dan Spectral Entropy Complexity Weighting.
    """
    def __init__(
        self,
        lambda_val: float = 0.5,
        local_window: int = 24,
        combine_mode: str = "multiplicative",
        normalize_weights: bool = True,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.lambda_val = lambda_val
        self.local_window = local_window
        self.combine_mode = combine_mode
        self.normalize_weights = normalize_weights
        self.eps = eps

    def _compute_temporal_weights(self, pred_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        # Langkah waktu t = 0, 1, ..., H - 1
        t = torch.arange(pred_len, device=device, dtype=dtype)
        # Bobot mengecil secara eksponensial untuk prediksi jangka panjang
        w_temp = torch.exp(-self.lambda_val * (t / max(pred_len, 1)))
        return w_temp.view(1, pred_len, 1)  # Shape: (1, H, 1)

    def _compute_complexity_weights(self, target: torch.Tensor) -> torch.Tensor:
        """
        Menghitung Complexity Weight berbasis Spectral Entropy pada local window.
        target: (B, H, C)
        """
        B, H, C = target.shape
        W = self.local_window

        # Padding simetris di kedua ujung horizon agar setiap titik t memiliki window berukuran W
        pad_left = W // 2
        pad_right = W - 1 - pad_left

        # Permute ke (B, C, H) untuk padding 1D pada dimensi waktu, lalu kembalikan ke (B, H + W - 1, C)
        padded = F.pad(target.permute(0, 2, 1), (pad_left, pad_right), mode="replicate").permute(0, 2, 1)

        # Ekstrak sliding window lokal -> Shape: (B, H, C, W)
        windows = padded.unfold(dimension=1, size=W, step=1)

        # Hilangkan komponen DC (mean lokal) agar pergeseran level tidak mendominasi frekuensi 0 Hz
        windows = windows - windows.mean(dim=-1, keepdim=True)

        # Hitung FFT real dan Power Spectral Density (PSD)
        fft_vals = torch.fft.rfft(windows, dim=-1)  # Shape: (B, H, C, K), K = W // 2 + 1
        psd = torch.abs(fft_vals) ** 2

        # Normalisasi PSD menjadi distribusi probabilitas
        psd_sum = psd.sum(dim=-1, keepdim=True)
        prob = psd / (psd_sum + self.eps)

        # Spectral Entropy ternormalisasi ke rentang [0, 1]
        num_freqs = prob.shape[-1]
        entropy = -torch.sum(prob * torch.log(prob + self.eps), dim=-1) / math.log(max(num_freqs, 2))

        # Jika sinyal lokal datar (psd_sum == 0), entropi = 0 (prediktabilitas penuh)
        entropy = torch.where(psd_sum.squeeze(-1) > self.eps, entropy, torch.zeros_like(entropy))

        # Kompleksitas tinggi -> bobot rendah
        w_comp = torch.clamp(1.0 - entropy, min=0.0, max=1.0)
        return w_comp  # Shape: (B, H, C)

    def forward(self, pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        """
        pred: (B, H, C)
        true: (B, H, C)
        """
        B, H, C = true.shape

        # Bobot dihitung dari ground truth tanpa gradien
        with torch.no_grad():
            w_temp = self._compute_temporal_weights(H, true.device, true.dtype)
            w_comp = self._compute_complexity_weights(true)

            if self.combine_mode == "convex":
                weights = self.lambda_val * w_temp + (1.0 - self.lambda_val) * w_comp
            else:
                weights = w_temp * w_comp

            if self.normalize_weights:
                weights = weights / (weights.mean() + self.eps)

        sq_error = (pred - true) ** 2
        return torch.mean(weights * sq_error)
