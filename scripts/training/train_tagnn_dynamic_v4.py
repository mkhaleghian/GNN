"""
TA-GNN Dynamic v4 Training Script

CRITICAL FIXES from v3:
1. BCE POS_WEIGHT: Fix class imbalance (16:1 zeros to positives)
2. FIXED GATE DIRECTION: Cold-start → spatial, Mature → temporal (INVERTED in v3!)
3. EARLY STOPPING ON CS-POS MAE: Not overall MAE
4. TRUE HURDLE LIKELIHOOD: Poisson/NegBin on positives only
5. AGE-CONSISTENT AUGMENTATION: Adjust age when masking history
6. MASK UNOPENED IN ATTENTION: Pre-open stations don't participate
7. COUNT REGULARIZER: Prevent count from floating on zeros

Usage:
    python scripts/training/train_tagnn_dynamic_v4.py --epochs 100
    python scripts/training/train_tagnn_dynamic_v4.py --epochs 100 --cold_start_augment 0.2

Author: EV_GNN Research Project
"""

import os
import sys
import json
import argparse
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT = os.environ.get('EV_GNN_ROOT', '/home/jovyan/GNN')


# =============================================================================
# Dataset with Age-Consistent Augmentation (FIX 5)
# =============================================================================

class EVChargingDatasetV4(Dataset):
    """
    Dataset with:
    - Time-varying age
    - AGE-CONSISTENT cold-start augmentation (when masking history, also reduce age)
    """
    
    def __init__(self, Y, M, time_features, time_index, station_open_times,
                 lookback=168, horizon=5, mode='train', 
                 train_ratio=0.7, val_ratio=0.15,
                 cold_start_augment_prob=0.0,
                 cold_start_max_age_days=14):  # Max age for augmented "cold-start"
        
        self.Y = torch.FloatTensor(Y)
        self.M = torch.FloatTensor(M)
        self.time_features = torch.FloatTensor(time_features)
        self.lookback = lookback
        self.horizon = horizon
        self.mode = mode
        self.cold_start_augment_prob = cold_start_augment_prob if mode == 'train' else 0.0
        self.cold_start_max_age_days = cold_start_max_age_days
        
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
        
        # Compute real age at this time
        current_time = self.time_index[t]
        real_ages = (current_time - self.station_open_times).astype('timedelta64[h]').astype(float) / (24 * 365.25)
        real_ages = np.maximum(real_ages, 0)
        ages = torch.FloatTensor(real_ages.copy())
        
        y_hist = self.Y[t-self.lookback:t, :].T.clone()
        m_hist = self.M[t-self.lookback:t, :].T.clone()
        
        # =================================================================
        # AGE-CONSISTENT AUGMENTATION (FIX 5)
        # When masking history, also set age to small value
        # =================================================================
        augmented_mask = torch.zeros(self.N, dtype=torch.bool)
        
        if self.cold_start_augment_prob > 0 and self.mode == 'train':
            # Select random stations to simulate cold-start
            augment_stations = torch.rand(self.N) < self.cold_start_augment_prob
            
            for i in range(self.N):
                if augment_stations[i] and ages[i] > 0:  # Only augment open stations
                    # Zero out history
                    y_hist[i, :] = 0
                    
                    # Set age to random small value (0 to max_age_days)
                    fake_age_days = torch.rand(1).item() * self.cold_start_max_age_days
                    ages[i] = fake_age_days / 365.25  # Convert to years
                    
                    # Adjust m_hist: keep last few hours as "open"
                    # (simulating a station that just opened)
                    hours_open = int(fake_age_days * 24)
                    hours_open = max(1, min(hours_open, self.lookback))
                    m_hist[i, :-hours_open] = 0  # Pre-open
                    m_hist[i, -hours_open:] = 1  # Open but no history yet
                    
                    augmented_mask[i] = True
        
        return {
            'y_hist': y_hist,
            'm_hist': m_hist,
            'time_hist': self.time_features[t-self.lookback:t],
            'y_target': self.Y[t:t+self.horizon, :].T,
            'm_target': self.M[t:t+self.horizon, :].T,
            'ages': ages,
            't_idx': t,
            'augmented': augmented_mask,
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
        
        self.continuous_proj = nn.Sequential(
            nn.Linear(4, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        
        self.provider_embed = nn.Embedding(num_providers, hidden_dim // 2)
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
    
    def forward(self, station_features, provider_ids):
        cont_embed = self.continuous_proj(station_features)
        prov_embed = self.provider_embed(provider_ids)
        combined = torch.cat([cont_embed, prov_embed], dim=-1)
        return self.output_proj(combined)


class TrulySoftGraphAttentionV4(nn.Module):
    """
    Graph Attention with:
    - Truly soft adjacency prior
    - Directional age bias (young → old)
    - MASK UNOPENED STATIONS (FIX 6)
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
        
        self.adj_bias = nn.Parameter(torch.ones(num_heads) * adj_bias_scale)
        self.age_bias = nn.Parameter(torch.ones(num_heads) * age_bias_scale)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, x, ages, static_adj=None, station_open_mask=None):
        """
        x: (B, N, hidden_dim)
        ages: (B, N) station ages
        static_adj: (N, N) adjacency
        station_open_mask: (B, N) - 1 if station is open, 0 if pre-open (FIX 6)
        """
        B, N, D = x.shape
        H = self.num_heads
        head_dim = self.head_dim
        
        Q = self.W_q(x).view(B, N, H, head_dim).transpose(1, 2)
        K = self.W_k(x).view(B, N, H, head_dim).transpose(1, 2)
        V = self.W_v(x).view(B, N, H, head_dim).transpose(1, 2)
        
        attn_logits = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        # Soft adjacency prior
        if static_adj is not None:
            adj_bias = static_adj.unsqueeze(0).unsqueeze(0)
            adj_bias = adj_bias * self.adj_bias.view(1, H, 1, 1)
            attn_logits = attn_logits + adj_bias
        
        # Directional age bias (young → old)
        age_i = ages.unsqueeze(-1)
        age_j = ages.unsqueeze(-2)
        relative_age = age_j - age_i
        age_direction_bias = torch.tanh(relative_age).unsqueeze(1)
        age_direction_bias = age_direction_bias * self.age_bias.view(1, H, 1, 1)
        attn_logits = attn_logits + age_direction_bias
        
        # =================================================================
        # MASK UNOPENED STATIONS (FIX 6)
        # Pre-open stations should not be attended to
        # =================================================================
        if station_open_mask is not None:
            # station_open_mask: (B, N) - 1 if open, 0 if pre-open
            # We want to mask keys (columns) that are pre-open
            key_mask = station_open_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N)
            attn_logits = attn_logits.masked_fill(key_mask == 0, -1e9)
        
        attn_weights = F.softmax(attn_logits, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        out = torch.matmul(attn_weights, V)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        out = self.out_proj(out)
        out = self.layer_norm(x + out)
        
        return out, attn_weights


class MonotonicAgeGate(nn.Module):
    """
    FIXED Age-Gated Fusion (FIX 2)
    
    Deterministic monotonic gate based on age:
    - Cold-start (young) → LOW g → MORE spatial (via 1-g)
    - Mature (old) → HIGH g → MORE temporal
    
    g(age) = sigmoid(a * (age_days - b))
    where a > 0 is enforced via softplus
    
    Then: h = (1-g) * h_spatial + g * h_temporal
    
    This ensures:
    - Young stations (age < b): g ≈ 0 → use spatial
    - Old stations (age > b): g ≈ 1 → use temporal
    """
    
    def __init__(self, hidden_dim, init_steepness=2.0, init_midpoint_years=0.5):
        super().__init__()
        
        # Learnable parameters for sigmoid curve
        # a controls steepness, b controls midpoint
        self.a_raw = nn.Parameter(torch.tensor(init_steepness))  # Will apply softplus
        self.b = nn.Parameter(torch.tensor(init_midpoint_years))  # Midpoint in years
    
    def forward(self, h_spatial, h_temporal, ages):
        """
        h_spatial: (B, N, hidden_dim)
        h_temporal: (B, N, hidden_dim)
        ages: (B, N) in years
        
        Returns: h_fused, gate_values
        """
        # Enforce a > 0 via softplus
        a = F.softplus(self.a_raw) + 0.1  # Minimum steepness
        
        # Compute gate: g = sigmoid(a * (age - b))
        # Young (age < b) → g < 0.5 → more spatial (1-g is high)
        # Old (age > b) → g > 0.5 → more temporal (g is high)
        g = torch.sigmoid(a * (ages - self.b))  # (B, N)
        
        # Expand to hidden_dim
        g_expanded = g.unsqueeze(-1)  # (B, N, 1)
        
        # Fuse: young → spatial, old → temporal
        # h = (1-g) * spatial + g * temporal
        h_fused = (1 - g_expanded) * h_spatial + g_expanded * h_temporal
        
        return h_fused, g  # Return scalar gate for logging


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

class TAGNNDynamicV4(nn.Module):
    """
    TA-GNN v4 with all critical fixes:
    1. m_hist as input
    2. Truly soft adjacency
    3. FIXED monotonic age gate (young→spatial, old→temporal)
    4. Mask unopened stations
    5. Proper hurdle output (logits for BCE)
    """
    
    def __init__(self, num_nodes, num_providers, time_feat_dim=7, 
                 hidden_dim=64, num_gnn_layers=2, num_temporal_layers=2,
                 num_heads=4, dropout=0.2, horizon=5, max_age=5.0):
        super().__init__()
        
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        self.age_embed_dim = 32
        
        # Input projection: y + m + time features
        self.input_proj = nn.Linear(2 + time_feat_dim, hidden_dim)
        
        # Station feature encoder
        self.station_encoder = StationFeatureEncoder(num_providers, hidden_dim, dropout)
        
        # Age embedding
        self.age_embedding = SinusoidalAgeEmbedding(self.age_embed_dim, max_age)
        
        # Feature fusion
        self.feature_fusion = nn.Linear(hidden_dim + hidden_dim + self.age_embed_dim, hidden_dim)
        
        # Graph attention layers
        self.gnn_layers = nn.ModuleList([
            TrulySoftGraphAttentionV4(hidden_dim, num_heads, dropout)
            for _ in range(num_gnn_layers)
        ])
        
        # Temporal encoder
        self.temporal_encoder = TemporalEncoder(hidden_dim, num_temporal_layers, dropout)
        
        # FIXED monotonic age gate
        self.age_gate = MonotonicAgeGate(hidden_dim)
        
        # Output heads
        # Count head (for positive magnitude)
        self.count_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon),
        )
        
        # Probability head - outputs LOGITS (not sigmoid) for BCEWithLogitsLoss
        self.prob_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, horizon),
        )
    
    def forward(self, y_hist, m_hist, time_features, ages, 
                station_features, provider_ids, static_adj=None):
        """
        Returns dict with:
        - count: softplus(count_head) - always positive
        - prob_logits: raw logits for BCEWithLogitsLoss
        - prob: sigmoid(prob_logits) - for inference
        - expected: prob * count
        - gate: gate values for analysis
        """
        B, N, T = y_hist.shape
        
        # Input embedding (with m_hist)
        y = y_hist.unsqueeze(-1)
        m = m_hist.unsqueeze(-1)
        
        if time_features.dim() == 2:
            time_features = time_features.unsqueeze(0).expand(B, -1, -1)
        time_exp = time_features.unsqueeze(1).expand(-1, N, -1, -1)
        
        h = torch.cat([y, m, time_exp], dim=-1)
        h = self.input_proj(h)
        
        # Station features
        station_embed = self.station_encoder(station_features, provider_ids)
        station_embed = station_embed.unsqueeze(0).unsqueeze(2).expand(B, -1, T, -1)
        
        # Age embedding
        age_embed = self.age_embedding(ages)
        age_embed_exp = age_embed.unsqueeze(2).expand(-1, -1, T, -1)
        
        # Feature fusion
        h = torch.cat([h, station_embed, age_embed_exp], dim=-1)
        h = self.feature_fusion(h)
        h = F.relu(h)
        
        # Compute station open mask from m_hist (last timestep)
        # If m_hist[:, :, -1] > 0, station is open
        station_open_mask = (m_hist[:, :, -1] > 0).float()
        
        # Spatial: Graph attention (with unopened masking)
        h_spatial = h[:, :, -1, :]
        
        attn_weights_list = []
        for gnn_layer in self.gnn_layers:
            h_spatial, attn_weights = gnn_layer(
                h_spatial, ages, static_adj, station_open_mask
            )
            attn_weights_list.append(attn_weights)
        
        # Temporal: GRU
        h_temporal = self.temporal_encoder(h)
        
        # FIXED monotonic age gate
        h_fused, gate_values = self.age_gate(h_spatial, h_temporal, ages)
        
        # Output
        count_pred = F.softplus(self.count_head(h_fused))  # Always positive
        prob_logits = self.prob_head(h_fused)  # Raw logits
        prob = torch.sigmoid(prob_logits)  # For inference
        
        return {
            'count': count_pred,
            'prob_logits': prob_logits,
            'prob': prob,
            'expected': prob * count_pred,
            'gate': gate_values,
            'attn': attn_weights_list,
        }


# =============================================================================
# Loss Functions (FIX 1, 4, 7)
# =============================================================================

class TrueHurdleLoss(nn.Module):
    """
    True Hurdle Loss with:
    1. BCE with pos_weight for class imbalance (FIX 1)
    2. Poisson/MSE on POSITIVES ONLY (FIX 4) 
    3. Count regularizer on zeros (FIX 7)
    """
    
    def __init__(self, pos_weight=16.0, count_loss='mse', 
                 classification_weight=0.5, count_reg_weight=0.01):
        super().__init__()
        self.pos_weight = pos_weight
        self.count_loss_type = count_loss
        self.classification_weight = classification_weight
        self.count_reg_weight = count_reg_weight
    
    def forward(self, output, target, mask):
        """
        output: dict with 'prob_logits', 'count', 'expected'
        target: (B, N, H) actual counts
        mask: (B, N, H) observation mask
        """
        prob_logits = output['prob_logits']
        count_pred = output['count']
        
        eps = 1e-8
        binary_target = (target > 0).float()
        
        # =================================================================
        # 1. Classification loss with pos_weight (FIX 1)
        # =================================================================
        pos_weight = torch.tensor([self.pos_weight], device=prob_logits.device)
        bce = F.binary_cross_entropy_with_logits(
            prob_logits, binary_target, 
            pos_weight=pos_weight,
            reduction='none'
        )
        bce_loss = (bce * mask).sum() / (mask.sum() + eps)
        
        # =================================================================
        # 2. Count loss on POSITIVES ONLY (FIX 4)
        # =================================================================
        positive_mask = mask * binary_target
        
        if self.count_loss_type == 'poisson':
            # Poisson NLL: lambda - y * log(lambda)
            poisson_nll = count_pred - target * torch.log(count_pred + eps)
            count_loss = (poisson_nll * positive_mask).sum() / (positive_mask.sum() + eps)
        else:  # MSE
            mse = (count_pred - target) ** 2
            count_loss = (mse * positive_mask).sum() / (positive_mask.sum() + eps)
        
        # =================================================================
        # 3. Count regularizer on zeros (FIX 7)
        # Prevent count from being large when prob is low
        # =================================================================
        zero_mask = mask * (1 - binary_target)
        count_reg = (count_pred ** 2 * zero_mask).sum() / (zero_mask.sum() + eps)
        
        # Total loss
        total = (self.classification_weight * bce_loss + 
                 (1 - self.classification_weight) * count_loss +
                 self.count_reg_weight * count_reg)
        
        return total, {
            'bce': bce_loss.item(),
            'count': count_loss.item(),
            'reg': count_reg.item(),
        }


# =============================================================================
# Evaluation
# =============================================================================

def comprehensive_evaluate(model, loader, device, static_adj, station_features, 
                           provider_ids, window_days=14):
    """Comprehensive evaluation with proper metrics."""
    model.eval()
    window_hours = window_days * 24
    
    all_data = {
        'expected': [], 'count': [], 'prob': [],
        'target': [], 'mask': [], 'ages_hours': [], 'gate': []
    }
    
    with torch.no_grad():
        for batch in loader:
            y_hist = batch['y_hist'].to(device)
            m_hist = batch['m_hist'].to(device)
            time_hist = batch['time_hist'].to(device)
            y_target = batch['y_target'].to(device)
            m_target = batch['m_target'].to(device)
            ages = batch['ages'].to(device)
            
            output = model(y_hist, m_hist, time_hist, ages,
                          station_features, provider_ids, static_adj)
            
            all_data['expected'].append(output['expected'].cpu())
            all_data['count'].append(output['count'].cpu())
            all_data['prob'].append(output['prob'].cpu())
            all_data['target'].append(y_target.cpu())
            all_data['mask'].append(m_target.cpu())
            all_data['ages_hours'].append((ages * 24 * 365.25).cpu())
            all_data['gate'].append(output['gate'].cpu())
    
    # Concatenate
    for k in all_data:
        all_data[k] = torch.cat(all_data[k], dim=0)
    
    # Flatten
    B, N, H = all_data['target'].shape
    expected = all_data['expected'].reshape(-1)
    prob = all_data['prob'].reshape(-1)
    target = all_data['target'].reshape(-1)
    mask = all_data['mask'].reshape(-1)
    ages_expanded = all_data['ages_hours'].unsqueeze(-1).expand(B, N, H).reshape(-1)
    
    valid = mask > 0
    positive = (target > 0) & valid
    cold_start = (ages_expanded < window_hours) & valid
    cold_start_positive = cold_start & (target > 0)
    post_cold = (ages_expanded >= window_hours) & valid
    
    metrics = {}
    
    # Overall
    if valid.sum() > 0:
        metrics['overall_mae'] = (expected[valid] - target[valid]).abs().mean().item()
        metrics['overall_rmse'] = ((expected[valid] - target[valid]) ** 2).mean().sqrt().item()
    
    # Cold-start
    if cold_start.sum() > 0:
        metrics['cold_start_mae'] = (expected[cold_start] - target[cold_start]).abs().mean().item()
        metrics['cold_start_count'] = int(cold_start.sum().item())
    
    # Post cold-start
    if post_cold.sum() > 0:
        metrics['post_cold_start_mae'] = (expected[post_cold] - target[post_cold]).abs().mean().item()
    
    # Positive-only
    if positive.sum() > 0:
        metrics['positive_only_mae'] = (expected[positive] - target[positive]).abs().mean().item()
        metrics['positive_only_rmse'] = ((expected[positive] - target[positive]) ** 2).mean().sqrt().item()
        metrics['positive_count'] = int(positive.sum().item())
    
    # Cold-start positive (KEY METRIC!)
    if cold_start_positive.sum() > 0:
        metrics['cold_start_positive_mae'] = (expected[cold_start_positive] - target[cold_start_positive]).abs().mean().item()
        metrics['cold_start_positive_count'] = int(cold_start_positive.sum().item())
    
    # Detection metrics
    if valid.sum() > 0:
        try:
            binary_target = (target[valid] > 0).float().numpy()
            binary_pred = prob[valid].numpy()
            metrics['auprc'] = average_precision_score(binary_target, binary_pred)
            metrics['auroc'] = roc_auc_score(binary_target, binary_pred)
        except:
            pass
    
    # Gate analysis
    gate_flat = all_data['gate'].reshape(-1)
    ages_flat = all_data['ages_hours'].reshape(-1) / (24 * 365.25)
    
    cold_gate_mask = ages_flat < (window_days / 365.25)
    mature_gate_mask = ages_flat > 1.0
    
    if cold_gate_mask.sum() > 0:
        metrics['gate_cold_start'] = gate_flat[cold_gate_mask].mean().item()
    if mature_gate_mask.sum() > 0:
        metrics['gate_mature'] = gate_flat[mature_gate_mask].mean().item()
    
    return metrics


# =============================================================================
# Training (FIX 3: Early stopping on CS-Pos MAE)
# =============================================================================

def train_epoch(model, loader, optimizer, criterion, device, 
                static_adj, station_features, provider_ids):
    model.train()
    total_loss = 0
    loss_components = {'bce': 0, 'count': 0, 'reg': 0}
    
    pbar = tqdm(loader, desc="Training")
    for batch in pbar:
        y_hist = batch['y_hist'].to(device)
        m_hist = batch['m_hist'].to(device)
        time_hist = batch['time_hist'].to(device)
        y_target = batch['y_target'].to(device)
        m_target = batch['m_target'].to(device)
        ages = batch['ages'].to(device)
        
        optimizer.zero_grad()
        
        output = model(y_hist, m_hist, time_hist, ages,
                      station_features, provider_ids, static_adj)
        
        loss, components = criterion(output, y_target, m_target)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        for k, v in components.items():
            loss_components[k] += v
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    n = len(loader)
    return total_loss / n, {k: v/n for k, v in loss_components.items()}


# =============================================================================
# Main
# =============================================================================

def main(args):
    print("=" * 70)
    print("   TA-GNN Dynamic v4 Training")
    print("   (BCE pos_weight, fixed gate, proper hurdle, age-consistent aug)")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    print(f"Cold-start augmentation: {args.cold_start_augment}")
    print(f"BCE pos_weight: {args.pos_weight}")
    
    # Load data
    print("\nLoading data...")
    data_path = f"{PROJECT_ROOT}/data/processed/tensors/data_v4.pt"
    
    if not os.path.exists(data_path):
        print(f"❌ Data not found: {data_path}")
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
    
    # Normalize station features
    has_coords = (station_features_raw[:, 1] != 0) | (station_features_raw[:, 2] != 0)
    sf_normalized = np.zeros((N, 4), dtype=np.float32)
    sf_normalized[:, 0] = (station_features_raw[:, 0] - station_features_raw[:, 0].mean()) / (station_features_raw[:, 0].std() + 1e-8)
    
    valid_lat = station_features_raw[has_coords, 1]
    valid_lon = station_features_raw[has_coords, 2]
    if len(valid_lat) > 0:
        sf_normalized[has_coords, 1] = (station_features_raw[has_coords, 1] - valid_lat.mean()) / (valid_lat.std() + 1e-8)
        sf_normalized[has_coords, 2] = (station_features_raw[has_coords, 2] - valid_lon.mean()) / (valid_lon.std() + 1e-8)
    sf_normalized[:, 3] = has_coords.astype(float)
    station_features = torch.FloatTensor(sf_normalized).to(device)
    
    # Compute class imbalance
    positive_count = (Y > 0).sum()
    observed_count = M.sum()
    zero_count = observed_count - positive_count
    actual_pos_weight = zero_count / positive_count
    print(f"\nData: T={T:,}, N={N}")
    print(f"Positive/Zero ratio: 1:{actual_pos_weight:.1f}")
    print(f"Using pos_weight: {args.pos_weight}")
    
    # Load adjacency
    adj_path = f"{PROJECT_ROOT}/data/graphs/adjacency_v4.pt"
    if os.path.exists(adj_path):
        adj_data = torch.load(adj_path, weights_only=False)
        static_adj = adj_data['A_distance'].float().to(device)
    else:
        static_adj = torch.eye(N).to(device)
    
    # Create datasets
    print("\nCreating datasets...")
    train_ds = EVChargingDatasetV4(
        Y, M, time_features, time_index, station_open_times,
        mode='train', cold_start_augment_prob=args.cold_start_augment
    )
    val_ds = EVChargingDatasetV4(Y, M, time_features, time_index, station_open_times, mode='val')
    test_ds = EVChargingDatasetV4(Y, M, time_features, time_index, station_open_times, mode='test')
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    
    # Create model
    print("\nCreating TA-GNN v4...")
    model = TAGNNDynamicV4(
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
    
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = TrueHurdleLoss(
        pos_weight=args.pos_weight,
        count_loss=args.count_loss,
        classification_weight=args.classification_weight,
        count_reg_weight=args.count_reg_weight,
    )
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    # Training
    checkpoint_dir = f"{PROJECT_ROOT}/checkpoints/tagnn_dynamic_v4"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    print("\n" + "=" * 70)
    print("Training...")
    print("=" * 70)
    
    # =================================================================
    # FIX 3: Track BOTH overall and CS-pos for model selection
    # =================================================================
    best_cs_pos_mae = float('inf')
    best_overall_mae = float('inf')
    patience_counter = 0
    history = {'train': [], 'val_overall_mae': [], 'val_cs_pos_mae': [], 'val_auprc': []}
    
    for epoch in range(1, args.epochs + 1):
        train_loss, loss_components = train_epoch(
            model, train_loader, optimizer, criterion, device,
            static_adj, station_features, provider_ids
        )
        
        val_metrics = comprehensive_evaluate(
            model, val_loader, device, static_adj, station_features,
            provider_ids, args.cold_start_days
        )
        
        scheduler.step()
        
        history['train'].append(float(train_loss))
        history['val_overall_mae'].append(float(val_metrics['overall_mae']))
        cs_pos_mae = val_metrics.get('cold_start_positive_mae', float('inf'))
        history['val_cs_pos_mae'].append(float(cs_pos_mae))
        history['val_auprc'].append(float(val_metrics.get('auprc', 0)))
        
        lr = optimizer.param_groups[0]['lr']
        gate_cold = val_metrics.get('gate_cold_start', 0)
        gate_mature = val_metrics.get('gate_mature', 0)
        auprc = val_metrics.get('auprc', 0)
        
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train: {train_loss:.4f} | "
              f"Val MAE: {val_metrics['overall_mae']:.4f} | "
              f"CS-Pos: {cs_pos_mae:.4f} | "
              f"AUPRC: {auprc:.4f} | "
              f"Gate: {gate_cold:.2f}/{gate_mature:.2f}")
        
        # =================================================================
        # FIX 3: Save best model based on CS-POS MAE (not overall)
        # =================================================================
        if cs_pos_mae < best_cs_pos_mae - 0.001:
            best_cs_pos_mae = cs_pos_mae
            patience_counter = 0
            torch.save(model.state_dict(), f"{checkpoint_dir}/best_model_cs_pos.pt")
            print(f"  ✓ Saved best CS-Pos (MAE: {best_cs_pos_mae:.4f})")
        else:
            patience_counter += 1
        
        # Also save best overall for comparison
        if val_metrics['overall_mae'] < best_overall_mae - 0.001:
            best_overall_mae = val_metrics['overall_mae']
            torch.save(model.state_dict(), f"{checkpoint_dir}/best_model_overall.pt")
        
        if patience_counter >= args.patience:
            print(f"\n⚠️ Early stopping at epoch {epoch}")
            break
    
    # Final evaluation (using CS-Pos best model)
    print("\n" + "=" * 70)
    print("Final Evaluation (Best CS-Pos Model)")
    print("=" * 70)
    
    model.load_state_dict(torch.load(f"{checkpoint_dir}/best_model_cs_pos.pt", weights_only=True))
    
    test_metrics = comprehensive_evaluate(
        model, test_loader, device, static_adj, station_features,
        provider_ids, args.cold_start_days
    )
    
    print(f"\n📊 Overall:")
    print(f"   MAE:  {test_metrics['overall_mae']:.4f}")
    print(f"   RMSE: {test_metrics['overall_rmse']:.4f}")
    
    print(f"\n📊 Positive-Only:")
    print(f"   MAE:  {test_metrics.get('positive_only_mae', 'N/A')}")
    print(f"   RMSE: {test_metrics.get('positive_only_rmse', 'N/A')}")
    
    print(f"\n📊 Cold-Start (first {args.cold_start_days} days):")
    print(f"   All MAE: {test_metrics.get('cold_start_mae', 'N/A')}")
    print(f"   Positive MAE: {test_metrics.get('cold_start_positive_mae', 'N/A')} ← KEY METRIC")
    
    print(f"\n📊 Detection:")
    print(f"   AUPRC: {test_metrics.get('auprc', 'N/A')}")
    print(f"   AUROC: {test_metrics.get('auroc', 'N/A')}")
    
    print(f"\n📊 Age-Gated Fusion (SHOULD BE: cold < mature):")
    print(f"   Gate (cold-start): {test_metrics.get('gate_cold_start', 'N/A'):.4f}")
    print(f"   Gate (mature):     {test_metrics.get('gate_mature', 'N/A'):.4f}")
    
    # Verify gate direction
    gate_cold = test_metrics.get('gate_cold_start', 0.5)
    gate_mature = test_metrics.get('gate_mature', 0.5)
    if gate_cold < gate_mature:
        print(f"   ✅ Gate direction CORRECT (cold {gate_cold:.3f} < mature {gate_mature:.3f})")
    else:
        print(f"   ⚠️ Gate direction still inverted!")
    
    # Save results
    results = {
        'test_metrics': {k: float(v) if isinstance(v, (float, np.floating)) else v 
                        for k, v in test_metrics.items()},
        'history': history,
        'config': vars(args),
        'best_cs_pos_mae': float(best_cs_pos_mae),
        'best_overall_mae': float(best_overall_mae),
        'model_params': {
            'age_gate_a': float((F.softplus(model.age_gate.a_raw) + 0.1).item()),
            'age_gate_b': float(model.age_gate.b.item()),
        }
    }
    
    with open(f"{checkpoint_dir}/results_v4.json", 'w') as f:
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
    parser.add_argument('--cold_start_augment', type=float, default=0.2,
                        help='Probability of masking station history during training')
    parser.add_argument('--pos_weight', type=float, default=16.0,
                        help='Positive weight for BCE loss (approx zeros/positives ratio)')
    parser.add_argument('--count_loss', type=str, default='mse', choices=['mse', 'poisson'])
    parser.add_argument('--classification_weight', type=float, default=0.5,
                        help='Weight for classification vs count loss')
    parser.add_argument('--count_reg_weight', type=float, default=0.01,
                        help='Weight for count regularizer on zeros')
    
    args = parser.parse_args()
    main(args)
