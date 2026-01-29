"""
TA-GNN Dynamic v2 Training Script

FIXES from v1:
1. TIME-VARYING AGE: Age computed per prediction time, not static
2. SOFT ADJACENCY PRIOR: Bias instead of hard mask
3. STATION FEATURES: Uses num_evses, lat/lon, provider
4. DIRECTIONAL AGE BIAS: Explicit young→old preference
5. POISSON LOSS: Count-aware objective (optional hurdle)
6. PROPER COLD-START EVAL: First W days of each station's operation

Usage:
    python scripts/training/train_tagnn_dynamic_v2.py --epochs 100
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
from datetime import datetime, timedelta

PROJECT_ROOT = os.environ.get('EV_GNN_ROOT', '/home/jovyan/GNN')


# =============================================================================
# Dataset with Time-Varying Age
# =============================================================================

class EVChargingDatasetV2(Dataset):
    """
    Dataset that computes station age AT EACH PREDICTION TIME.
    
    Key difference from v1:
    - v1: age is static per station (uses final operational_years)
    - v2: age is dynamic per sample (age at time t)
    """
    
    def __init__(self, Y, M, time_features, time_index, station_open_times,
                 lookback=168, horizon=5, mode='train', 
                 train_ratio=0.7, val_ratio=0.15):
        
        self.Y = torch.FloatTensor(Y)
        self.M = torch.FloatTensor(M)
        self.time_features = torch.FloatTensor(time_features)
        self.lookback = lookback
        self.horizon = horizon
        
        # Store for time-varying age calculation
        self.time_index = time_index  # numpy datetime64 array
        self.station_open_times = station_open_times  # numpy datetime64 array (N,)
        
        T, N = Y.shape
        self.T, self.N = T, N
        
        # Time splits
        train_end = int(T * train_ratio)
        val_end = int(T * (train_ratio + val_ratio))
        
        if mode == 'train':
            self.time_start = lookback
            self.time_end = train_end - horizon
        elif mode == 'val':
            self.time_start = train_end
            self.time_end = val_end - horizon
        else:  # test
            self.time_start = val_end
            self.time_end = T - horizon
        
        self.valid_times = list(range(self.time_start, self.time_end))
    
    def __len__(self):
        return len(self.valid_times)
    
    def __getitem__(self, idx):
        t = self.valid_times[idx]
        
        # Get current timestamp
        current_time = self.time_index[t]
        
        # Compute age for each station AT THIS TIME (in years)
        # age = (current_time - open_time) / (365.25 days)
        ages = (current_time - self.station_open_times).astype('timedelta64[h]').astype(float) / (24 * 365.25)
        ages = np.maximum(ages, 0)  # Can't have negative age
        ages = torch.FloatTensor(ages)
        
        return {
            'y_hist': self.Y[t-self.lookback:t, :].T,      # (N, lookback)
            'm_hist': self.M[t-self.lookback:t, :].T,      # (N, lookback)
            'time_hist': self.time_features[t-self.lookback:t],  # (lookback, feat_dim)
            'y_target': self.Y[t:t+self.horizon, :].T,     # (N, horizon)
            'm_target': self.M[t:t+self.horizon, :].T,     # (N, horizon)
            'ages': ages,                                   # (N,) - AGE AT THIS TIME
            't_idx': t,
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
        
        # Frequency bands
        freqs = torch.exp(torch.linspace(0, math.log(max_age + 1), embed_dim // 2))
        self.register_buffer('freq_bands', freqs)
    
    def forward(self, age):
        """
        age: (N,) or (B, N) tensor of ages in years
        Returns: (..., embed_dim) embedding
        """
        if age.dim() == 1:
            age = age.unsqueeze(-1)  # (N, 1)
        else:
            age = age.unsqueeze(-1)  # (B, N, 1)
        
        # Normalize age
        age_norm = age / self.max_age
        
        # Apply frequency bands
        angles = age_norm * self.freq_bands * math.pi
        
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class StationFeatureEncoder(nn.Module):
    """Encode static station features (num_evses, lat, lon, provider)."""
    
    def __init__(self, num_providers, hidden_dim, dropout=0.1):
        super().__init__()
        
        # Continuous features: [num_evses, lat, lon]
        self.continuous_proj = nn.Sequential(
            nn.Linear(3, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        
        # Provider embedding
        self.provider_embed = nn.Embedding(num_providers, hidden_dim // 2)
        
        # Final projection
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
    
    def forward(self, station_features, provider_ids):
        """
        station_features: (N, 3) - [num_evses, lat, lon]
        provider_ids: (N,) - provider indices
        """
        cont_embed = self.continuous_proj(station_features)
        prov_embed = self.provider_embed(provider_ids)
        
        combined = torch.cat([cont_embed, prov_embed], dim=-1)
        return self.output_proj(combined)


class DynamicGraphAttentionV2(nn.Module):
    """
    Graph Attention with:
    1. SOFT adjacency prior (bias, not hard mask)
    2. DIRECTIONAL age bias (young → old)
    3. Per-sample age (not static)
    """
    
    def __init__(self, hidden_dim, num_heads=4, dropout=0.1, 
                 adj_bias_scale=1.0, age_bias_scale=0.5):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = math.sqrt(self.head_dim)
        
        # Q, K, V projections
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        
        # Output projection
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Learnable adjacency bias scale (per head)
        self.adj_bias = nn.Parameter(torch.ones(num_heads) * adj_bias_scale)
        
        # Learnable age bias scale (per head) - for directional young→old
        self.age_bias = nn.Parameter(torch.ones(num_heads) * age_bias_scale)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, x, ages, static_adj=None):
        """
        x: (B, N, hidden_dim) node features
        ages: (B, N) station ages at current prediction time
        static_adj: (N, N) adjacency matrix (used as soft prior)
        
        Returns: (B, N, hidden_dim) updated features
        """
        B, N, D = x.shape
        H = self.num_heads
        head_dim = self.head_dim
        
        # Q, K, V
        Q = self.W_q(x).view(B, N, H, head_dim).transpose(1, 2)  # (B, H, N, d)
        K = self.W_k(x).view(B, N, H, head_dim).transpose(1, 2)
        V = self.W_v(x).view(B, N, H, head_dim).transpose(1, 2)
        
        # Content-based attention
        attn_logits = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # (B, H, N, N)
        
        # =================================================================
        # SOFT ADJACENCY PRIOR (bias, not mask!)
        # =================================================================
        if static_adj is not None:
            # Convert adjacency to log-space bias
            adj_bias = torch.log(static_adj + 1e-6)  # (N, N)
            adj_bias = adj_bias.unsqueeze(0).unsqueeze(0)  # (1, 1, N, N)
            
            # Apply learnable per-head scaling
            adj_bias = adj_bias * self.adj_bias.view(1, H, 1, 1)
            
            attn_logits = attn_logits + adj_bias
        
        # =================================================================
        # DIRECTIONAL AGE BIAS (young → old preference)
        # =================================================================
        # ages: (B, N)
        # Compute relative age: age_j - age_i (positive when j is older)
        age_i = ages.unsqueeze(-1)  # (B, N, 1)
        age_j = ages.unsqueeze(-2)  # (B, 1, N)
        relative_age = age_j - age_i  # (B, N, N) - positive when target is older
        
        # Apply ReLU so only positive (older targets) get bonus
        # This encodes: "young stations should attend MORE to older stations"
        age_direction_bias = F.relu(relative_age)  # (B, N, N)
        age_direction_bias = age_direction_bias.unsqueeze(1)  # (B, 1, N, N)
        
        # Apply learnable per-head scaling
        age_direction_bias = age_direction_bias * self.age_bias.view(1, H, 1, 1)
        
        attn_logits = attn_logits + age_direction_bias
        
        # =================================================================
        # Softmax and apply
        # =================================================================
        attn_weights = F.softmax(attn_logits, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention
        out = torch.matmul(attn_weights, V)  # (B, H, N, d)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        
        # Output projection + residual + norm
        out = self.out_proj(out)
        out = self.layer_norm(x + out)
        
        return out, attn_weights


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
            bidirectional=False,
        )
    
    def forward(self, x):
        """
        x: (B, N, T, hidden_dim)
        Returns: (B, N, hidden_dim)
        """
        B, N, T, D = x.shape
        
        # Reshape for GRU: (B*N, T, D)
        x = x.view(B * N, T, D)
        
        # GRU
        output, _ = self.gru(x)
        
        # Take last time step
        output = output[:, -1, :]  # (B*N, D)
        
        return output.view(B, N, D)


# =============================================================================
# Main Model
# =============================================================================

class TAGNNDynamicV2(nn.Module):
    """
    Temporal-Adaptive Graph Neural Network v2
    
    Key improvements:
    1. Station features input
    2. Soft adjacency prior
    3. Directional age bias
    4. Time-varying age (passed per sample)
    """
    
    def __init__(self, num_nodes, num_providers, time_feat_dim=7, 
                 hidden_dim=64, num_gnn_layers=2, num_temporal_layers=2,
                 num_heads=4, dropout=0.2, horizon=5, max_age=5.0):
        super().__init__()
        
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        self.age_embed_dim = 32
        
        # Input projection (demand + time features)
        self.input_proj = nn.Linear(1 + time_feat_dim, hidden_dim)
        
        # Station feature encoder
        self.station_encoder = StationFeatureEncoder(
            num_providers=num_providers,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        
        # Age embedding
        self.age_embedding = SinusoidalAgeEmbedding(self.age_embed_dim, max_age)
        
        # Combine: hidden + station_features + age_embed
        self.feature_fusion = nn.Linear(hidden_dim + hidden_dim + self.age_embed_dim, hidden_dim)
        
        # Dynamic Graph Attention layers
        self.gnn_layers = nn.ModuleList([
            DynamicGraphAttentionV2(hidden_dim, num_heads, dropout)
            for _ in range(num_gnn_layers)
        ])
        
        # Temporal encoder
        self.temporal_encoder = TemporalEncoder(hidden_dim, num_temporal_layers, dropout)
        
        # Output head (two-head for hurdle model)
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon),
        )
        
        # Optional: probability head for hurdle model
        self.prob_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, horizon),
        )
    
    def forward(self, y_hist, m_hist, time_features, ages, 
                station_features, provider_ids, static_adj=None):
        """
        y_hist: (B, N, T) historical demand
        m_hist: (B, N, T) historical mask
        time_features: (B, T, feat_dim) time features
        ages: (B, N) station ages AT CURRENT PREDICTION TIME
        station_features: (N, 3) static station features
        provider_ids: (N,) provider indices
        static_adj: (N, N) adjacency matrix
        
        Returns: 
            count_pred: (B, N, horizon) predicted counts
            prob_pred: (B, N, horizon) probability of non-zero (for hurdle)
        """
        B, N, T = y_hist.shape
        
        # =================================================================
        # Input Embedding
        # =================================================================
        # Combine demand with time features
        y = y_hist.unsqueeze(-1)  # (B, N, T, 1)
        
        if time_features.dim() == 2:
            time_features = time_features.unsqueeze(0).expand(B, -1, -1)
        time_exp = time_features.unsqueeze(1).expand(-1, N, -1, -1)  # (B, N, T, feat)
        
        h = torch.cat([y, time_exp], dim=-1)  # (B, N, T, 1+feat)
        h = self.input_proj(h)  # (B, N, T, hidden)
        
        # =================================================================
        # Station Features (static, broadcast across time)
        # =================================================================
        station_embed = self.station_encoder(station_features, provider_ids)  # (N, hidden)
        station_embed = station_embed.unsqueeze(0).unsqueeze(2)  # (1, N, 1, hidden)
        station_embed = station_embed.expand(B, -1, T, -1)  # (B, N, T, hidden)
        
        # =================================================================
        # Age Embedding (dynamic, per sample)
        # =================================================================
        age_embed = self.age_embedding(ages)  # (B, N, age_embed_dim)
        age_embed = age_embed.unsqueeze(2).expand(-1, -1, T, -1)  # (B, N, T, age_embed)
        
        # =================================================================
        # Feature Fusion
        # =================================================================
        h = torch.cat([h, station_embed, age_embed], dim=-1)
        h = self.feature_fusion(h)
        h = F.relu(h)
        
        # =================================================================
        # Spatial: Dynamic Graph Attention (on last time step)
        # =================================================================
        h_spatial = h[:, :, -1, :]  # (B, N, hidden)
        
        attn_weights_list = []
        for gnn_layer in self.gnn_layers:
            h_spatial, attn_weights = gnn_layer(h_spatial, ages, static_adj)
            attn_weights_list.append(attn_weights)
        
        # =================================================================
        # Temporal: GRU over history
        # =================================================================
        h_temporal = self.temporal_encoder(h)  # (B, N, hidden)
        
        # =================================================================
        # Output
        # =================================================================
        h_out = torch.cat([h_spatial, h_temporal], dim=-1)  # (B, N, hidden*2)
        
        # Count prediction (use softplus for non-negative)
        count_pred = self.output_head(h_out)  # (B, N, horizon)
        count_pred = F.softplus(count_pred)
        
        # Probability prediction (for hurdle model)
        prob_pred = self.prob_head(h_out)  # (B, N, horizon)
        prob_pred = torch.sigmoid(prob_pred)
        
        return count_pred, prob_pred, attn_weights_list


# =============================================================================
# Loss Functions
# =============================================================================

class PoissonNLLLoss(nn.Module):
    """Poisson Negative Log-Likelihood loss for count data."""
    
    def __init__(self):
        super().__init__()
    
    def forward(self, pred, target, mask):
        """
        pred: predicted rate (lambda), must be positive
        target: actual counts
        mask: observation mask
        """
        # Poisson NLL: lambda - y * log(lambda) + log(y!)
        # We ignore the log(y!) term as it's constant w.r.t. pred
        eps = 1e-8
        nll = pred - target * torch.log(pred + eps)
        
        # Apply mask
        masked_nll = nll * mask
        
        return masked_nll.sum() / (mask.sum() + eps)


class HurdleLoss(nn.Module):
    """
    Hurdle model loss for zero-inflated count data.
    
    Two components:
    1. Binary classification: is count > 0?
    2. Truncated Poisson: what is the count given count > 0?
    """
    
    def __init__(self, alpha=0.5):
        super().__init__()
        self.alpha = alpha  # weight for classification loss
        self.bce = nn.BCELoss(reduction='none')
    
    def forward(self, count_pred, prob_pred, target, mask):
        """
        count_pred: predicted count (rate)
        prob_pred: predicted probability of non-zero
        target: actual counts
        mask: observation mask
        """
        eps = 1e-8
        
        # Binary target: 1 if count > 0
        binary_target = (target > 0).float()
        
        # Classification loss (BCE)
        bce_loss = self.bce(prob_pred, binary_target)
        bce_loss = (bce_loss * mask).sum() / (mask.sum() + eps)
        
        # Count loss (only on positive samples)
        positive_mask = mask * binary_target
        poisson_nll = count_pred - target * torch.log(count_pred + eps)
        count_loss = (poisson_nll * positive_mask).sum() / (positive_mask.sum() + eps)
        
        return self.alpha * bce_loss + (1 - self.alpha) * count_loss


# =============================================================================
# Cold-Start Evaluation (Time-Relative)
# =============================================================================

def evaluate_cold_start_windows(model, test_loader, device, static_adj, 
                                 station_features, provider_ids,
                                 window_days=14):
    """
    Evaluate performance on COLD-START WINDOWS.
    
    Cold-start window = first W days after each station opens.
    This is the correct evaluation protocol for cold-start claims.
    """
    model.eval()
    
    results = {
        'cold_start_window': {'preds': [], 'targets': [], 'masks': []},
        'post_cold_start': {'preds': [], 'targets': [], 'masks': []},
    }
    
    window_hours = window_days * 24
    
    with torch.no_grad():
        for batch in test_loader:
            y_hist = batch['y_hist'].to(device)
            m_hist = batch['m_hist'].to(device)
            time_hist = batch['time_hist'].to(device)
            y_target = batch['y_target'].to(device)
            m_target = batch['m_target'].to(device)
            ages = batch['ages'].to(device)  # (B, N) in years
            
            # Forward pass
            count_pred, prob_pred, _ = model(
                y_hist, m_hist, time_hist, ages,
                station_features, provider_ids, static_adj
            )
            
            # Convert ages to hours for window check
            ages_hours = ages * 24 * 365.25  # (B, N)
            
            # Cold-start mask: stations within first W days
            cold_start_mask = (ages_hours < window_hours).unsqueeze(-1)  # (B, N, 1)
            cold_start_mask = cold_start_mask.expand_as(m_target)  # (B, N, horizon)
            
            # Separate predictions
            cs_mask = m_target * cold_start_mask.float()
            post_cs_mask = m_target * (~cold_start_mask).float()
            
            results['cold_start_window']['preds'].append(count_pred.cpu())
            results['cold_start_window']['targets'].append(y_target.cpu())
            results['cold_start_window']['masks'].append(cs_mask.cpu())
            
            results['post_cold_start']['preds'].append(count_pred.cpu())
            results['post_cold_start']['targets'].append(y_target.cpu())
            results['post_cold_start']['masks'].append(post_cs_mask.cpu())
    
    # Compute metrics
    metrics = {}
    for key, data in results.items():
        preds = torch.cat(data['preds']).reshape(-1)
        targets = torch.cat(data['targets']).reshape(-1)
        masks = torch.cat(data['masks']).reshape(-1)
        
        valid = masks > 0
        if valid.sum() > 0:
            mae = (preds[valid] - targets[valid]).abs().mean().item()
            rmse = ((preds[valid] - targets[valid]) ** 2).mean().sqrt().item()
            metrics[f'{key}_mae'] = mae
            metrics[f'{key}_rmse'] = rmse
            metrics[f'{key}_count'] = int(valid.sum().item())
    
    return metrics


# =============================================================================
# Training Function
# =============================================================================

def train_epoch(model, loader, optimizer, criterion, device, 
                static_adj, station_features, provider_ids):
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
        
        count_pred, prob_pred, _ = model(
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


def evaluate(model, loader, criterion, device, static_adj, 
             station_features, provider_ids):
    model.eval()
    total_loss = 0
    all_preds, all_targets, all_masks = [], [], []
    
    with torch.no_grad():
        for batch in loader:
            y_hist = batch['y_hist'].to(device)
            m_hist = batch['m_hist'].to(device)
            time_hist = batch['time_hist'].to(device)
            y_target = batch['y_target'].to(device)
            m_target = batch['m_target'].to(device)
            ages = batch['ages'].to(device)
            
            count_pred, prob_pred, _ = model(
                y_hist, m_hist, time_hist, ages,
                station_features, provider_ids, static_adj
            )
            
            loss = criterion(count_pred, prob_pred, y_target, m_target)
            total_loss += loss.item()
            
            all_preds.append(count_pred.cpu())
            all_targets.append(y_target.cpu())
            all_masks.append(m_target.cpu())
    
    preds = torch.cat(all_preds).reshape(-1)
    targets = torch.cat(all_targets).reshape(-1)
    masks = torch.cat(all_masks).reshape(-1)
    
    valid = masks > 0
    mae = (preds[valid] - targets[valid]).abs().mean().item()
    rmse = ((preds[valid] - targets[valid]) ** 2).mean().sqrt().item()
    
    return {
        'loss': total_loss / len(loader),
        'mae': mae,
        'rmse': rmse,
    }


# =============================================================================
# Main
# =============================================================================

def main(args):
    print("=" * 70)
    print("   TA-GNN Dynamic v2 Training")
    print("   (Fixed: time-varying age, soft prior, station features)")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # =========================================================================
    # Load Data (v4 format)
    # =========================================================================
    print("\nLoading data (v4 format)...")
    
    data_path = f"{PROJECT_ROOT}/data/processed/tensors/data_v4.pt"
    if not os.path.exists(data_path):
        print(f"❌ Data file not found: {data_path}")
        print("   Run preprocess_v4.py first!")
        sys.exit(1)
    
    data = torch.load(data_path, weights_only=False)
    
    Y = data['Y'].numpy()
    M = data['M'].numpy()
    time_features = data['time_features'].numpy()
    time_index = data['time_index']
    station_open_times = data['station_open_times']
    station_features = data['station_features'].float().to(device)
    provider_ids = data['provider_ids'].long().to(device)
    provider_list = data['provider_list']
    
    T, N = Y.shape
    num_providers = len(provider_list)
    
    print(f"Data: T={T:,}, N={N}")
    print(f"Mask coverage: {M.mean()*100:.2f}%")
    print(f"Providers: {provider_list}")
    
    # Load adjacency
    adj_path = f"{PROJECT_ROOT}/data/graphs/adjacency_v4.pt"
    if os.path.exists(adj_path):
        adj_data = torch.load(adj_path, weights_only=False)
        static_adj = adj_data['A_distance'].float().to(device)
        print(f"Adjacency edges: {(static_adj > 0).sum().item() - N}")
    else:
        print("⚠️ No adjacency file, using identity")
        static_adj = torch.eye(N).to(device)
    
    # =========================================================================
    # Create Datasets
    # =========================================================================
    print("\nCreating datasets...")
    
    train_ds = EVChargingDatasetV2(Y, M, time_features, time_index, station_open_times, mode='train')
    val_ds = EVChargingDatasetV2(Y, M, time_features, time_index, station_open_times, mode='val')
    test_ds = EVChargingDatasetV2(Y, M, time_features, time_index, station_open_times, mode='test')
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    
    # =========================================================================
    # Create Model
    # =========================================================================
    print("\nCreating TA-GNN Dynamic v2...")
    
    model = TAGNNDynamicV2(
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
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {num_params:,}")
    
    # =========================================================================
    # Training Setup
    # =========================================================================
    criterion = HurdleLoss(alpha=0.3)  # 30% classification, 70% count
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    # =========================================================================
    # Training Loop
    # =========================================================================
    print("\n" + "=" * 70)
    print("Training...")
    print("=" * 70)
    
    best_mae = float('inf')
    patience_counter = 0
    history = {'train': [], 'val_mae': [], 'val_rmse': []}
    
    checkpoint_dir = f"{PROJECT_ROOT}/checkpoints/tagnn_dynamic_v2"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device,
            static_adj, station_features, provider_ids
        )
        
        val_metrics = evaluate(
            model, val_loader, criterion, device,
            static_adj, station_features, provider_ids
        )
        
        scheduler.step()
        
        history['train'].append(float(train_loss))
        history['val_mae'].append(float(val_metrics['mae']))
        history['val_rmse'].append(float(val_metrics['rmse']))
        
        lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train: {train_loss:.4f} | "
              f"Val MAE: {val_metrics['mae']:.4f} | "
              f"RMSE: {val_metrics['rmse']:.4f} | "
              f"LR: {lr:.6f}")
        
        if val_metrics['mae'] < best_mae - 0.001:
            best_mae = val_metrics['mae']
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
    
    test_metrics = evaluate(
        model, test_loader, criterion, device,
        static_adj, station_features, provider_ids
    )
    
    print(f"\n📊 Overall Test Results:")
    print(f"   MAE:  {test_metrics['mae']:.4f}")
    print(f"   RMSE: {test_metrics['rmse']:.4f}")
    
    # Cold-start window evaluation
    print(f"\n📊 Cold-Start Window Evaluation (first {args.cold_start_days} days):")
    cs_metrics = evaluate_cold_start_windows(
        model, test_loader, device, static_adj,
        station_features, provider_ids,
        window_days=args.cold_start_days
    )
    
    for key, value in cs_metrics.items():
        print(f"   {key}: {value:.4f}" if isinstance(value, float) else f"   {key}: {value}")
    
    # =========================================================================
    # Save Results
    # =========================================================================
    results = {
        'test': {
            'mae': float(test_metrics['mae']),
            'rmse': float(test_metrics['rmse']),
        },
        'cold_start_metrics': {k: float(v) if isinstance(v, (float, np.floating)) else v 
                               for k, v in cs_metrics.items()},
        'history': history,
        'config': vars(args),
    }
    
    with open(f"{checkpoint_dir}/results_v2.json", 'w') as f:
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
    parser.add_argument('--cold_start_days', type=int, default=14,
                        help='Window size for cold-start evaluation (days)')
    
    args = parser.parse_args()
    main(args)
