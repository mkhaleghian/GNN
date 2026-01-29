"""
TA-GNN Dynamic v3 Training Script

COMPREHENSIVE FIXES:
1. m_hist as input (distinguish pre-open vs open-zero)
2. Truly soft adjacency prior (not hard mask)
3. Age-gated fusion (spatial vs temporal balance)
4. Normalized station features
5. Cold-start augmentation during training
6. Multiple evaluation metrics (AUPRC, positive-only MAE, expected MAE)
7. Both Hurdle and MSE loss options
8. Proper hurdle evaluation (prob × count)

Usage:
    python scripts/training/train_tagnn_dynamic_v3.py --epochs 100 --loss_type mse
    python scripts/training/train_tagnn_dynamic_v3.py --epochs 100 --loss_type hurdle
"""

import os
import sys
import json
import argparse
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT = os.environ.get('EV_GNN_ROOT', '/home/jovyan/GNN')


# =============================================================================
# Dataset with Time-Varying Age + Cold-Start Augmentation
# =============================================================================

class EVChargingDatasetV3(Dataset):
    """
    Dataset with:
    - Time-varying age (age at prediction time)
    - Cold-start augmentation option (mask history during training)
    """
    
    def __init__(self, Y, M, time_features, time_index, station_open_times,
                 lookback=168, horizon=5, mode='train', 
                 train_ratio=0.7, val_ratio=0.15,
                 cold_start_augment_prob=0.0):  # Probability of masking history
        
        self.Y = torch.FloatTensor(Y)
        self.M = torch.FloatTensor(M)
        self.time_features = torch.FloatTensor(time_features)
        self.lookback = lookback
        self.horizon = horizon
        self.mode = mode
        self.cold_start_augment_prob = cold_start_augment_prob if mode == 'train' else 0.0
        
        self.time_index = time_index
        self.station_open_times = station_open_times
        
        T, N = Y.shape
        self.T, self.N = T, N
        
        train_end = int(T * train_ratio)
        val_end = int(T * (train_ratio + val_ratio))
        
        if mode == 'train':
            self.time_start = lookback
            self.time_end = train_end - horizon
        elif mode == 'val':
            self.time_start = train_end
            self.time_end = val_end - horizon
        else:
            self.time_start = val_end
            self.time_end = T - horizon
        
        self.valid_times = list(range(self.time_start, self.time_end))
    
    def __len__(self):
        return len(self.valid_times)
    
    def __getitem__(self, idx):
        t = self.valid_times[idx]
        
        # Compute age at this time
        current_time = self.time_index[t]
        ages = (current_time - self.station_open_times).astype('timedelta64[h]').astype(float) / (24 * 365.25)
        ages = np.maximum(ages, 0)
        ages = torch.FloatTensor(ages)
        
        y_hist = self.Y[t-self.lookback:t, :].T.clone()  # (N, lookback)
        m_hist = self.M[t-self.lookback:t, :].T.clone()  # (N, lookback)
        
        # Cold-start augmentation: randomly mask some stations' history
        augment_mask = torch.ones(self.N)
        if self.cold_start_augment_prob > 0 and self.mode == 'train':
            # Select random stations to "cold-start"
            mask = torch.rand(self.N) < self.cold_start_augment_prob
            augment_mask[mask] = 0
            y_hist[mask, :] = 0  # Zero out history
            # Keep m_hist as is (station is open, just no history available)
        
        return {
            'y_hist': y_hist,
            'm_hist': m_hist,
            'time_hist': self.time_features[t-self.lookback:t],
            'y_target': self.Y[t:t+self.horizon, :].T,
            'm_target': self.M[t:t+self.horizon, :].T,
            'ages': ages,
            't_idx': t,
            'augment_mask': augment_mask,  # 1 = normal, 0 = history masked
        }


# =============================================================================
# Model Components
# =============================================================================

class SinusoidalAgeEmbedding(nn.Module):
    """Sinusoidal encoding for station operational age."""
    
    def __init__(self, embed_dim, max_age=5.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_age = max_age
        freqs = torch.exp(torch.linspace(0, math.log(max_age + 1), embed_dim // 2))
        self.register_buffer('freq_bands', freqs)
    
    def forward(self, age):
        if age.dim() == 1:
            age = age.unsqueeze(-1)
        else:
            age = age.unsqueeze(-1)
        age_norm = age / self.max_age
        angles = age_norm * self.freq_bands * math.pi
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class StationFeatureEncoder(nn.Module):
    """Encode static station features with proper normalization."""
    
    def __init__(self, num_providers, hidden_dim, dropout=0.1):
        super().__init__()
        
        # Continuous features: [num_evses, lat, lon, has_coords]
        self.continuous_proj = nn.Sequential(
            nn.Linear(4, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        
        self.provider_embed = nn.Embedding(num_providers, hidden_dim // 2)
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
    
    def forward(self, station_features, provider_ids):
        """
        station_features: (N, 4) - [num_evses_norm, lat_norm, lon_norm, has_coords]
        """
        cont_embed = self.continuous_proj(station_features)
        prov_embed = self.provider_embed(provider_ids)
        combined = torch.cat([cont_embed, prov_embed], dim=-1)
        return self.output_proj(combined)


class TrulySoftGraphAttention(nn.Module):
    """
    Graph Attention with TRULY SOFT adjacency prior.
    
    Key fixes:
    1. Non-edges get ZERO bias (not -13.8 from log(1e-6))
    2. Directional age bias (young → old)
    3. m_hist awareness through input
    """
    
    def __init__(self, hidden_dim, num_heads=4, dropout=0.1, 
                 adj_bias_scale=2.0, age_bias_scale=0.5):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = math.sqrt(self.head_dim)
        
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Learnable scales (per head)
        self.adj_bias = nn.Parameter(torch.ones(num_heads) * adj_bias_scale)
        self.age_bias = nn.Parameter(torch.ones(num_heads) * age_bias_scale)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, x, ages, static_adj=None):
        """
        x: (B, N, hidden_dim)
        ages: (B, N) station ages
        static_adj: (N, N) adjacency (used as SOFT prior)
        """
        B, N, D = x.shape
        H = self.num_heads
        head_dim = self.head_dim
        
        Q = self.W_q(x).view(B, N, H, head_dim).transpose(1, 2)
        K = self.W_k(x).view(B, N, H, head_dim).transpose(1, 2)
        V = self.W_v(x).view(B, N, H, head_dim).transpose(1, 2)
        
        # Content-based attention
        attn_logits = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        # =================================================================
        # TRULY SOFT ADJACENCY PRIOR
        # Non-edges get 0 bias, edges get positive bias
        # =================================================================
        if static_adj is not None:
            # Option: use adj directly as bias (no log!)
            # This means edges get bonus, non-edges get nothing (not penalty)
            adj_bias = static_adj.unsqueeze(0).unsqueeze(0)  # (1, 1, N, N)
            adj_bias = adj_bias * self.adj_bias.view(1, H, 1, 1)
            attn_logits = attn_logits + adj_bias
        
        # =================================================================
        # DIRECTIONAL AGE BIAS (young → old)
        # =================================================================
        age_i = ages.unsqueeze(-1)  # (B, N, 1)
        age_j = ages.unsqueeze(-2)  # (B, 1, N)
        relative_age = age_j - age_i  # Positive when j is older
        
        # Soft version: use tanh to bound the bias
        age_direction_bias = torch.tanh(relative_age)  # (B, N, N) in [-1, 1]
        age_direction_bias = age_direction_bias.unsqueeze(1)  # (B, 1, N, N)
        age_direction_bias = age_direction_bias * self.age_bias.view(1, H, 1, 1)
        
        attn_logits = attn_logits + age_direction_bias
        
        # Softmax
        attn_weights = F.softmax(attn_logits, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply
        out = torch.matmul(attn_weights, V)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        out = self.out_proj(out)
        out = self.layer_norm(x + out)
        
        return out, attn_weights


class AgeGatedFusion(nn.Module):
    """
    Age-dependent gate for spatial vs temporal fusion.
    
    Young stations → rely more on spatial (neighbors)
    Old stations → rely more on temporal (self-history)
    
    g = sigmoid(W_g * age_embed)
    h = g * h_spatial + (1-g) * h_temporal
    """
    
    def __init__(self, hidden_dim, age_embed_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(age_embed_dim, hidden_dim),
            nn.Sigmoid(),
        )
    
    def forward(self, h_spatial, h_temporal, age_embed):
        """
        h_spatial: (B, N, hidden_dim)
        h_temporal: (B, N, hidden_dim)
        age_embed: (B, N, age_embed_dim)
        
        Returns: (B, N, hidden_dim), gate_values
        """
        g = self.gate(age_embed)  # (B, N, hidden_dim)
        
        # Invert: young (small age) → small g → more spatial
        # We want: young → spatial, old → temporal
        # So: h = (1-g) * spatial + g * temporal
        # Where g is high for old stations
        
        h_fused = (1 - g) * h_spatial + g * h_temporal
        
        return h_fused, g.mean(dim=-1)  # Return mean gate for logging


class TemporalEncoder(nn.Module):
    """GRU-based temporal encoder."""
    
    def __init__(self, hidden_dim, num_layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
    
    def forward(self, x):
        B, N, T, D = x.shape
        x = x.view(B * N, T, D)
        output, _ = self.gru(x)
        return output[:, -1, :].view(B, N, D)


# =============================================================================
# Main Model
# =============================================================================

class TAGNNDynamicV3(nn.Module):
    """
    TA-GNN v3 with all improvements:
    - m_hist as input
    - Truly soft adjacency
    - Age-gated fusion
    - Proper station features
    """
    
    def __init__(self, num_nodes, num_providers, time_feat_dim=7, 
                 hidden_dim=64, num_gnn_layers=2, num_temporal_layers=2,
                 num_heads=4, dropout=0.2, horizon=5, max_age=5.0,
                 use_hurdle=False):
        super().__init__()
        
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        self.age_embed_dim = 32
        self.use_hurdle = use_hurdle
        
        # Input projection: y + m + time features
        # m_hist distinguishes pre-open (m=0) from open-zero (m=1, y=0)
        self.input_proj = nn.Linear(2 + time_feat_dim, hidden_dim)  # +1 for m_hist
        
        # Station feature encoder
        self.station_encoder = StationFeatureEncoder(num_providers, hidden_dim, dropout)
        
        # Age embedding
        self.age_embedding = SinusoidalAgeEmbedding(self.age_embed_dim, max_age)
        
        # Feature fusion
        self.feature_fusion = nn.Linear(hidden_dim + hidden_dim + self.age_embed_dim, hidden_dim)
        
        # Graph attention layers (truly soft)
        self.gnn_layers = nn.ModuleList([
            TrulySoftGraphAttention(hidden_dim, num_heads, dropout)
            for _ in range(num_gnn_layers)
        ])
        
        # Temporal encoder
        self.temporal_encoder = TemporalEncoder(hidden_dim, num_temporal_layers, dropout)
        
        # Age-gated fusion
        self.age_gated_fusion = AgeGatedFusion(hidden_dim, self.age_embed_dim)
        
        # Output heads
        self.count_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon),
        )
        
        if use_hurdle:
            self.prob_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, horizon),
            )
    
    def forward(self, y_hist, m_hist, time_features, ages, 
                station_features, provider_ids, static_adj=None):
        """
        y_hist: (B, N, T) historical demand
        m_hist: (B, N, T) historical mask (NOW USED!)
        time_features: (B, T, feat_dim)
        ages: (B, N) station ages
        station_features: (N, 4) normalized features
        provider_ids: (N,)
        static_adj: (N, N)
        """
        B, N, T = y_hist.shape
        
        # =================================================================
        # Input Embedding (with m_hist!)
        # =================================================================
        y = y_hist.unsqueeze(-1)  # (B, N, T, 1)
        m = m_hist.unsqueeze(-1)  # (B, N, T, 1)
        
        if time_features.dim() == 2:
            time_features = time_features.unsqueeze(0).expand(B, -1, -1)
        time_exp = time_features.unsqueeze(1).expand(-1, N, -1, -1)
        
        # Concatenate y, m, time_features
        h = torch.cat([y, m, time_exp], dim=-1)  # (B, N, T, 2+feat)
        h = self.input_proj(h)  # (B, N, T, hidden)
        
        # =================================================================
        # Station Features
        # =================================================================
        station_embed = self.station_encoder(station_features, provider_ids)
        station_embed = station_embed.unsqueeze(0).unsqueeze(2).expand(B, -1, T, -1)
        
        # =================================================================
        # Age Embedding
        # =================================================================
        age_embed = self.age_embedding(ages)  # (B, N, age_embed_dim)
        age_embed_exp = age_embed.unsqueeze(2).expand(-1, -1, T, -1)
        
        # =================================================================
        # Feature Fusion
        # =================================================================
        h = torch.cat([h, station_embed, age_embed_exp], dim=-1)
        h = self.feature_fusion(h)
        h = F.relu(h)
        
        # =================================================================
        # Spatial: Graph Attention (on last time step)
        # =================================================================
        h_spatial = h[:, :, -1, :]
        
        attn_weights_list = []
        for gnn_layer in self.gnn_layers:
            h_spatial, attn_weights = gnn_layer(h_spatial, ages, static_adj)
            attn_weights_list.append(attn_weights)
        
        # =================================================================
        # Temporal: GRU
        # =================================================================
        h_temporal = self.temporal_encoder(h)
        
        # =================================================================
        # Age-Gated Fusion
        # =================================================================
        h_fused, gate_values = self.age_gated_fusion(h_spatial, h_temporal, age_embed)
        
        # =================================================================
        # Output
        # =================================================================
        count_pred = self.count_head(h_fused)
        count_pred = F.softplus(count_pred)
        
        if self.use_hurdle:
            prob_pred = torch.sigmoid(self.prob_head(h_fused))
            return count_pred, prob_pred, attn_weights_list, gate_values
        else:
            return count_pred, None, attn_weights_list, gate_values


# =============================================================================
# Loss Functions
# =============================================================================

class CombinedLoss(nn.Module):
    """
    Flexible loss supporting both MSE and Hurdle modes.
    """
    
    def __init__(self, mode='mse', hurdle_alpha=0.3):
        super().__init__()
        self.mode = mode
        self.hurdle_alpha = hurdle_alpha
    
    def forward(self, count_pred, prob_pred, target, mask):
        eps = 1e-8
        valid = mask > 0
        
        if self.mode == 'mse':
            # Simple MSE on all observed samples
            mse = (count_pred - target) ** 2
            loss = (mse * mask).sum() / (mask.sum() + eps)
            return loss
        
        elif self.mode == 'hurdle':
            # Classification: is y > 0?
            binary_target = (target > 0).float()
            bce = F.binary_cross_entropy(prob_pred, binary_target, reduction='none')
            bce_loss = (bce * mask).sum() / (mask.sum() + eps)
            
            # Regression on expected value
            expected = prob_pred * count_pred
            mse = (expected - target) ** 2
            reg_loss = (mse * mask).sum() / (mask.sum() + eps)
            
            return self.hurdle_alpha * bce_loss + (1 - self.hurdle_alpha) * reg_loss


# =============================================================================
# Comprehensive Evaluation
# =============================================================================

def comprehensive_evaluate(model, loader, device, static_adj, station_features, 
                           provider_ids, window_days=14, use_hurdle=False):
    """
    Comprehensive evaluation with multiple metrics:
    1. Overall MAE/RMSE
    2. Cold-start window MAE (first W days)
    3. Positive-only MAE (when y > 0)
    4. AUPRC for detecting non-zero events
    5. Expected value MAE (prob × count for hurdle)
    """
    model.eval()
    window_hours = window_days * 24
    
    all_data = {
        'count_pred': [], 'prob_pred': [], 'expected': [],
        'target': [], 'mask': [], 'ages_hours': [], 'gate_values': []
    }
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            y_hist = batch['y_hist'].to(device)
            m_hist = batch['m_hist'].to(device)
            time_hist = batch['time_hist'].to(device)
            y_target = batch['y_target'].to(device)
            m_target = batch['m_target'].to(device)
            ages = batch['ages'].to(device)
            
            count_pred, prob_pred, _, gate_values = model(
                y_hist, m_hist, time_hist, ages,
                station_features, provider_ids, static_adj
            )
            
            if use_hurdle and prob_pred is not None:
                expected = prob_pred * count_pred
            else:
                expected = count_pred
                prob_pred = (count_pred > 0.5).float()  # Pseudo-probability
            
            all_data['count_pred'].append(count_pred.cpu())
            all_data['prob_pred'].append(prob_pred.cpu())
            all_data['expected'].append(expected.cpu())
            all_data['target'].append(y_target.cpu())
            all_data['mask'].append(m_target.cpu())
            all_data['ages_hours'].append((ages * 24 * 365.25).cpu())
            all_data['gate_values'].append(gate_values.cpu())
    
    # Concatenate
    for k in all_data:
        all_data[k] = torch.cat(all_data[k], dim=0)
    
    # Flatten for metrics
    expected = all_data['expected'].reshape(-1)
    count_pred = all_data['count_pred'].reshape(-1)
    prob_pred = all_data['prob_pred'].reshape(-1)
    target = all_data['target'].reshape(-1)
    mask = all_data['mask'].reshape(-1)
    
    # Expand ages to match target shape
    B, N, H = all_data['target'].shape
    ages_expanded = all_data['ages_hours'].unsqueeze(-1).expand(B, N, H).reshape(-1)
    
    valid = mask > 0
    positive = (target > 0) & valid
    cold_start = (ages_expanded < window_hours) & valid
    cold_start_positive = cold_start & (target > 0)
    post_cold = (ages_expanded >= window_hours) & valid
    
    metrics = {}
    
    # 1. Overall metrics (on expected value)
    if valid.sum() > 0:
        metrics['overall_mae'] = (expected[valid] - target[valid]).abs().mean().item()
        metrics['overall_rmse'] = ((expected[valid] - target[valid]) ** 2).mean().sqrt().item()
    
    # 2. Cold-start window
    if cold_start.sum() > 0:
        metrics['cold_start_mae'] = (expected[cold_start] - target[cold_start]).abs().mean().item()
        metrics['cold_start_count'] = int(cold_start.sum().item())
    
    # 3. Post cold-start
    if post_cold.sum() > 0:
        metrics['post_cold_start_mae'] = (expected[post_cold] - target[post_cold]).abs().mean().item()
    
    # 4. Positive-only MAE (important!)
    if positive.sum() > 0:
        metrics['positive_only_mae'] = (expected[positive] - target[positive]).abs().mean().item()
        metrics['positive_only_rmse'] = ((expected[positive] - target[positive]) ** 2).mean().sqrt().item()
        metrics['positive_count'] = int(positive.sum().item())
    
    # 5. Cold-start positive-only (key metric!)
    if cold_start_positive.sum() > 0:
        metrics['cold_start_positive_mae'] = (expected[cold_start_positive] - target[cold_start_positive]).abs().mean().item()
        metrics['cold_start_positive_count'] = int(cold_start_positive.sum().item())
    
    # 6. AUPRC for non-zero detection
    if valid.sum() > 0:
        try:
            binary_target = (target[valid] > 0).float().numpy()
            binary_pred = prob_pred[valid].numpy()
            metrics['auprc'] = average_precision_score(binary_target, binary_pred)
            metrics['auroc'] = roc_auc_score(binary_target, binary_pred)
        except:
            pass
    
    # 7. Gate analysis
    gate_flat = all_data['gate_values'].reshape(-1)
    ages_flat = all_data['ages_hours'].reshape(-1) / (24 * 365.25)  # Back to years
    
    # Average gate for cold-start vs mature
    cold_gate_mask = ages_flat < (window_days / 365.25)
    mature_gate_mask = ages_flat > 1.0
    
    if cold_gate_mask.sum() > 0:
        metrics['gate_cold_start'] = gate_flat[cold_gate_mask].mean().item()
    if mature_gate_mask.sum() > 0:
        metrics['gate_mature'] = gate_flat[mature_gate_mask].mean().item()
    
    return metrics


# =============================================================================
# Training
# =============================================================================

def train_epoch(model, loader, optimizer, criterion, device, 
                static_adj, station_features, provider_ids, use_hurdle):
    model.train()
    total_loss = 0
    
    pbar = tqdm(loader, desc="Training")
    for batch in pbar:
        y_hist = batch['y_hist'].to(device)
        m_hist = batch['m_hist'].to(device)
        time_hist = batch['time_hist'].to(device)
        y_target = batch['y_target'].to(device)
        m_target = batch['m_target'].to(device)
        ages = batch['ages'].to(device)
        
        optimizer.zero_grad()
        
        count_pred, prob_pred, _, _ = model(
            y_hist, m_hist, time_hist, ages,
            station_features, provider_ids, static_adj
        )
        
        loss = criterion(count_pred, prob_pred, y_target, m_target)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / len(loader)


# =============================================================================
# Main
# =============================================================================

def main(args):
    print("=" * 70)
    print("   TA-GNN Dynamic v3 Training")
    print("   (m_hist input, soft prior, age-gated fusion)")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    print(f"Loss type: {args.loss_type}")
    print(f"Cold-start augmentation: {args.cold_start_augment}")
    
    # =========================================================================
    # Load Data
    # =========================================================================
    print("\nLoading data...")
    data_path = f"{PROJECT_ROOT}/data/processed/tensors/data_v4.pt"
    
    if not os.path.exists(data_path):
        print(f"❌ Data not found: {data_path}")
        print("   Run preprocess_v4.py first!")
        sys.exit(1)
    
    data = torch.load(data_path, weights_only=False)
    
    Y = data['Y'].numpy()
    M = data['M'].numpy()
    time_features = data['time_features'].numpy()
    time_index = data['time_index']
    station_open_times = data['station_open_times']
    station_features_raw = data['station_features'].numpy()
    provider_ids = data['provider_ids'].long().to(device)
    provider_list = data['provider_list']
    
    T, N = Y.shape
    num_providers = len(provider_list)
    
    # =========================================================================
    # Normalize Station Features
    # =========================================================================
    print("\nNormalizing station features...")
    
    # [num_evses, lat, lon] → [num_evses_norm, lat_norm, lon_norm, has_coords]
    has_coords = (station_features_raw[:, 1] != 0) | (station_features_raw[:, 2] != 0)
    
    # Z-score normalize (handle missing coords)
    sf_normalized = np.zeros((N, 4), dtype=np.float32)
    
    # num_evses
    sf_normalized[:, 0] = (station_features_raw[:, 0] - station_features_raw[:, 0].mean()) / (station_features_raw[:, 0].std() + 1e-8)
    
    # lat/lon (only for stations with coords)
    valid_lat = station_features_raw[has_coords, 1]
    valid_lon = station_features_raw[has_coords, 2]
    
    if len(valid_lat) > 0:
        lat_mean, lat_std = valid_lat.mean(), valid_lat.std() + 1e-8
        lon_mean, lon_std = valid_lon.mean(), valid_lon.std() + 1e-8
        
        sf_normalized[has_coords, 1] = (station_features_raw[has_coords, 1] - lat_mean) / lat_std
        sf_normalized[has_coords, 2] = (station_features_raw[has_coords, 2] - lon_mean) / lon_std
    
    sf_normalized[:, 3] = has_coords.astype(float)
    
    station_features = torch.FloatTensor(sf_normalized).to(device)
    
    print(f"Data: T={T:,}, N={N}")
    print(f"Mask coverage: {M.mean()*100:.2f}%")
    print(f"Stations with coords: {has_coords.sum()}/{N}")
    
    # Load adjacency
    adj_path = f"{PROJECT_ROOT}/data/graphs/adjacency_v4.pt"
    if os.path.exists(adj_path):
        adj_data = torch.load(adj_path, weights_only=False)
        static_adj = adj_data['A_distance'].float().to(device)
    else:
        static_adj = torch.eye(N).to(device)
    
    # =========================================================================
    # Create Datasets
    # =========================================================================
    print("\nCreating datasets...")
    
    train_ds = EVChargingDatasetV3(
        Y, M, time_features, time_index, station_open_times, 
        mode='train', cold_start_augment_prob=args.cold_start_augment
    )
    val_ds = EVChargingDatasetV3(Y, M, time_features, time_index, station_open_times, mode='val')
    test_ds = EVChargingDatasetV3(Y, M, time_features, time_index, station_open_times, mode='test')
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    
    # =========================================================================
    # Create Model
    # =========================================================================
    print("\nCreating TA-GNN v3...")
    
    use_hurdle = args.loss_type == 'hurdle'
    
    model = TAGNNDynamicV3(
        num_nodes=N,
        num_providers=num_providers,
        time_feat_dim=time_features.shape[1],
        hidden_dim=args.hidden_dim,
        num_gnn_layers=args.num_gnn_layers,
        num_temporal_layers=args.num_temporal_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        horizon=args.horizon,
        max_age=5.0,
        use_hurdle=use_hurdle,
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {num_params:,}")
    
    # =========================================================================
    # Training
    # =========================================================================
    criterion = CombinedLoss(mode=args.loss_type)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    checkpoint_dir = f"{PROJECT_ROOT}/checkpoints/tagnn_dynamic_v3_{args.loss_type}"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    print("\n" + "=" * 70)
    print("Training...")
    print("=" * 70)
    
    best_mae = float('inf')
    patience_counter = 0
    history = {'train': [], 'val_mae': []}
    
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device,
            static_adj, station_features, provider_ids, use_hurdle
        )
        
        val_metrics = comprehensive_evaluate(
            model, val_loader, device, static_adj, station_features, 
            provider_ids, args.cold_start_days, use_hurdle
        )
        
        scheduler.step()
        
        history['train'].append(float(train_loss))
        history['val_mae'].append(float(val_metrics['overall_mae']))
        
        lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train: {train_loss:.4f} | "
              f"Val MAE: {val_metrics['overall_mae']:.4f} | "
              f"Pos MAE: {val_metrics.get('positive_only_mae', 0):.4f} | "
              f"LR: {lr:.6f}")
        
        if val_metrics['overall_mae'] < best_mae - 0.001:
            best_mae = val_metrics['overall_mae']
            patience_counter = 0
            torch.save(model.state_dict(), f"{checkpoint_dir}/best_model.pt")
            print(f"  ✓ Saved (MAE: {best_mae:.4f})")
        else:
            patience_counter += 1
        
        if patience_counter >= args.patience:
            print(f"\n⚠️ Early stopping at epoch {epoch}")
            break
    
    # =========================================================================
    # Final Evaluation
    # =========================================================================
    print("\n" + "=" * 70)
    print("Final Evaluation")
    print("=" * 70)
    
    model.load_state_dict(torch.load(f"{checkpoint_dir}/best_model.pt", weights_only=True))
    
    test_metrics = comprehensive_evaluate(
        model, test_loader, device, static_adj, station_features,
        provider_ids, args.cold_start_days, use_hurdle
    )
    
    print(f"\n📊 Overall Test Results:")
    print(f"   Overall MAE:  {test_metrics['overall_mae']:.4f}")
    print(f"   Overall RMSE: {test_metrics['overall_rmse']:.4f}")
    
    print(f"\n📊 Positive-Only Metrics:")
    print(f"   Positive MAE:  {test_metrics.get('positive_only_mae', 'N/A')}")
    print(f"   Positive RMSE: {test_metrics.get('positive_only_rmse', 'N/A')}")
    print(f"   Positive Count: {test_metrics.get('positive_count', 'N/A')}")
    
    print(f"\n📊 Cold-Start Window (first {args.cold_start_days} days):")
    print(f"   Cold-Start MAE: {test_metrics.get('cold_start_mae', 'N/A')}")
    print(f"   Cold-Start Positive MAE: {test_metrics.get('cold_start_positive_mae', 'N/A')}")
    
    print(f"\n📊 Detection Metrics:")
    print(f"   AUPRC: {test_metrics.get('auprc', 'N/A')}")
    print(f"   AUROC: {test_metrics.get('auroc', 'N/A')}")
    
    print(f"\n📊 Age-Gated Fusion Analysis:")
    print(f"   Gate (cold-start): {test_metrics.get('gate_cold_start', 'N/A'):.4f}")
    print(f"   Gate (mature): {test_metrics.get('gate_mature', 'N/A'):.4f}")
    
    # Save results
    results = {
        'test_metrics': {k: float(v) if isinstance(v, (float, np.floating)) else v 
                        for k, v in test_metrics.items()},
        'history': history,
        'config': vars(args),
    }
    
    with open(f"{checkpoint_dir}/results_v3.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Results saved to {checkpoint_dir}/")
    
    return model, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--num_gnn_layers', type=int, default=2)
    parser.add_argument('--num_temporal_layers', type=int, default=2)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--horizon', type=int, default=5)
    parser.add_argument('--patience', type=int, default=25)
    parser.add_argument('--cold_start_days', type=int, default=14)
    parser.add_argument('--loss_type', type=str, default='mse', choices=['mse', 'hurdle'])
    parser.add_argument('--cold_start_augment', type=float, default=0.0,
                        help='Probability of masking station history during training (0-1)')
    
    args = parser.parse_args()
    main(args)
