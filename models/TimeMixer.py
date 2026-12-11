import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Autoformer_EncDec import series_decomp
from layers.Embed import DataEmbedding_wo_pos
from layers.StandardNorm import Normalize


class LinearCrossAttention(nn.Module):
    ...
class LinearCrossAttention(nn.Module):
    """
    Linear Cross-Attention dengan kompleksitas O(N * d^2) menggunakan kernel ELU + 1.
    Memetakan informasi dari panjang sekuens sumber (K, V) ke panjang sekuens target (Q)
    tanpa bergantung pada panjang input (seq_len).
    """
    def __init__(self, d_model, n_heads=4, dropout=0.1):
        super(LinearCrossAttention, self).__init__()
        # Pastikan d_model habis dibagi n_heads (di ETTm1, d_model default biasanya 16)
        if d_model % n_heads != 0:
            n_heads = 2 if d_model % 2 == 0 else 1
            
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def feature_map(self, x):
        # Kernel positif agar perkalian matriks bisa dipisah (associative property)
        return F.elu(x) + 1.0

    def forward(self, query, key, value, eps=1e-6):
        # query: (B, T_target, d_model)
        # key, value: (B, T_source, d_model)
        B, T_q, _ = query.shape
        _, T_k, _ = key.shape

        Q = self.q_proj(query).view(B, T_q, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_proj(key).view(B, T_k, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v_proj(value).view(B, T_k, self.n_heads, self.d_head).transpose(1, 2)

        Q = self.feature_map(Q)
        K = self.feature_map(K)

        # Hitung K^T * V terlebih dahulu -> bentuk (B, n_heads, d_head, d_head)
        KV = torch.einsum("bhnd,bhne->bhde", K, V)
        
        # Faktor normalisasi
        K_sum = K.sum(dim=2) # (B, n_heads, d_head)
        Z = 1.0 / (torch.einsum("bhnd,bhd->bhn", Q, K_sum) + eps)

        # Kalikan Q dengan KV dan normalisasi -> bentuk (B, n_heads, T_q, d_head)
        out = torch.einsum("bhnd,bhde,bhn->bhne", Q, KV, Z)
        out = out.transpose(1, 2).contiguous().view(B, T_q, self.d_model)

        return self.dropout(self.out_proj(out))


class MultiScaleSeasonMixing(nn.Module):
    """
    Bottom-up mixing season pattern dengan Linear Cross-Attention
    """
    def __init__(self, configs):
        super(MultiScaleSeasonMixing, self).__init__()
        n_heads = getattr(configs, 'n_heads', 4)
        self.down_sampling_layers = nn.ModuleList([
            LinearCrossAttention(configs.d_model, n_heads=n_heads, dropout=configs.dropout)
            for _ in range(configs.down_sampling_layers)
        ])

    def forward(self, season_list):
        # season_list[i] berbentuk (B, d_model, T_i)
        out_high = season_list[0]
        out_low = season_list[1]
        out_season_list = [out_high.permute(0, 2, 1)]

        for i in range(len(season_list) - 1):
            # Permute ke (B, T, d_model) untuk proses atensi
            q = out_low.permute(0, 2, 1)
            kv = out_high.permute(0, 2, 1)
            
            out_low_res = self.down_sampling_layers[i](q, kv, kv).permute(0, 2, 1)
            out_low = out_low + out_low_res
            out_high = out_low
            if i + 2 <= len(season_list) - 1:
                out_low = season_list[i + 2]
            out_season_list.append(out_high.permute(0, 2, 1))

        return out_season_list


class MultiScaleTrendMixing(nn.Module):
    """
    Top-down mixing trend pattern dengan Linear Cross-Attention
    """
    def __init__(self, configs):
        super(MultiScaleTrendMixing, self).__init__()
        n_heads = getattr(configs, 'n_heads', 4)
        self.up_sampling_layers = nn.ModuleList([
            LinearCrossAttention(configs.d_model, n_heads=n_heads, dropout=configs.dropout)
            for _ in range(configs.down_sampling_layers)
        ])

    def forward(self, trend_list):
        trend_list_reverse = trend_list.copy()
        trend_list_reverse.reverse()
        out_low = trend_list_reverse[0]
        out_high = trend_list_reverse[1]
        out_trend_list = [out_low.permute(0, 2, 1)]

        for i in range(len(trend_list_reverse) - 1):
            # Permute ke (B, T, d_model) untuk proses atensi
            q = out_high.permute(0, 2, 1)
            kv = out_low.permute(0, 2, 1)
            
            out_high_res = self.up_sampling_layers[i](q, kv, kv).permute(0, 2, 1)
            out_high = out_high + out_high_res
            out_low = out_high
            if i + 2 <= len(trend_list_reverse) - 1:
                out_high = trend_list_reverse[i + 2]
            out_trend_list.append(out_low.permute(0, 2, 1))

        out_trend_list.reverse()
        return out_trend_list