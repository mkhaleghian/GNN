"""
Baseline Comparison v3 for TA-GNN Paper

Comprehensive evaluation with multiple metrics:
1. Overall MAE/RMSE (all observed hours)
2. Positive-only MAE (when y > 0)
3. Cold-start window MAE (first 14 days)
4. Cold-start positive-only MAE (key metric!)
5. AUPRC for non-zero detection

Baselines:
1. Historical Average
2. Last Value (Persistence)
3. LSTM-only
4. Static GCN
5. Static GAT
6. TA-GNN v3 (our method)

Usage:
    python scripts/training/run_baselines_v3.py
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import average_precision_score, roc_auc_score
import math

PROJECT_ROOT = os.environ.get('EV_GNN_ROOT', '/home/jovyan/GNN')


# =============================================================================
# Dataset
# =============================================================================

class EVChargingDatasetV3(Dataset):
    def __init__(self, Y, M, time_features, time_index, station_open_times,
                 lookback=168, horizon=5, mode='train', 
                 train_ratio=0.7, val_ratio=0.15):
        
        self.Y = torch.FloatTensor(Y)
        self.M = torch.FloatTensor(M)
        self.time_features = torch.FloatTensor(time_features)
        self.lookback = lookback
        self.horizon = horizon
        self.time_index = time_index
        self.station_open_times = station_open_times
        
        T, N = Y.shape
        train_end = int(T * train_ratio)
        val_end = int(T * (train_ratio + val_ratio))
        
        if mode == 'train':
            self.time_start, self.time_end = lookback, train_end - horizon
        elif mode == 'val':
            self.time_start, self.time_end = train_end, val_end - horizon
        else:
            self.time_start, self.time_end = val_end, T - horizon
        
        self.valid_times = list(range(self.time_start, self.time_end))
    
    def __len__(self):
        return len(self.valid_times)
    
    def __getitem__(self, idx):
        t = self.valid_times[idx]
        current_time = self.time_index[t]
        ages = (current_time - self.station_open_times).astype('timedelta64[h]').astype(float) / (24 * 365.25)
        ages = np.maximum(ages, 0)
        
        return {
            'y_hist': self.Y[t-self.lookback:t, :].T,
            'm_hist': self.M[t-self.lookback:t, :].T,
            'time_hist': self.time_features[t-self.lookback:t],
            'y_target': self.Y[t:t+self.horizon, :].T,
            'm_target': self.M[t:t+self.horizon, :].T,
            'ages': torch.FloatTensor(ages),
            't_idx': t,
        }


# =============================================================================
# Baseline Models
# =============================================================================

class HistoricalAverage:
    def __init__(self):
        self.name = "Historical Average"
    
    def predict(self, y_hist, m_hist):
        B, N, T = y_hist.shape
        # Average over observed history
        masked = y_hist * m_hist
        sums = masked.sum(dim=2)
        counts = m_hist.sum(dim=2) + 1e-8
        mean_val = (sums / counts).unsqueeze(-1)
        return mean_val.expand(B, N, 5)


class LastValue:
    def __init__(self):
        self.name = "Last Value"
    
    def predict(self, y_hist, m_hist):
        B, N, T = y_hist.shape
        return y_hist[:, :, -1:].expand(B, N, 5)


class LSTMOnly(nn.Module):
    def __init__(self, num_nodes, time_feat_dim=7, hidden_dim=64, 
                 num_layers=2, dropout=0.2, horizon=5):
        super().__init__()
        self.name = "LSTM-only"
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        
        # Input: y + m + time
        self.input_proj = nn.Linear(2 + time_feat_dim, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers, 
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, horizon),
        )
    
    def forward(self, y_hist, m_hist, time_features, ages, station_features, provider_ids, adj):
        B, N, T = y_hist.shape
        
        if time_features.dim() == 2:
            time_features = time_features.unsqueeze(0).expand(B, -1, -1)
        
        y = y_hist.unsqueeze(-1)
        m = m_hist.unsqueeze(-1)
        time_exp = time_features.unsqueeze(1).expand(-1, N, -1, -1)
        h = torch.cat([y, m, time_exp], dim=-1)
        h = self.input_proj(h)
        
        h = h.view(B * N, T, self.hidden_dim)
        h, _ = self.lstm(h)
        h = h[:, -1, :]
        
        pred = self.output_proj(h)
        pred = pred.view(B, N, self.horizon)
        return F.softplus(pred)


class StaticGCN(nn.Module):
    def __init__(self, num_nodes, time_feat_dim=7, hidden_dim=64,
                 num_layers=2, dropout=0.2, horizon=5):
        super().__init__()
        self.name = "Static GCN"
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        
        self.input_proj = nn.Linear(2 + time_feat_dim, hidden_dim)
        
        self.gcn_layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)
        ])
        self.gcn_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        self.gru = nn.GRU(hidden_dim, hidden_dim, 2, batch_first=True, dropout=dropout)
        
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon),
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, y_hist, m_hist, time_features, ages, station_features, provider_ids, adj):
        B, N, T = y_hist.shape
        
        if time_features.dim() == 2:
            time_features = time_features.unsqueeze(0).expand(B, -1, -1)
        
        y = y_hist.unsqueeze(-1)
        m = m_hist.unsqueeze(-1)
        time_exp = time_features.unsqueeze(1).expand(-1, N, -1, -1)
        h = torch.cat([y, m, time_exp], dim=-1)
        h = self.input_proj(h)
        
        h_spatial = h[:, :, -1, :]
        for gcn, norm in zip(self.gcn_layers, self.gcn_norms):
            h_agg = torch.matmul(adj, h_spatial)
            h_agg = gcn(h_agg)
            h_agg = F.relu(h_agg)
            h_agg = self.dropout(h_agg)
            h_spatial = norm(h_spatial + h_agg)
        
        h_temp = h.view(B * N, T, self.hidden_dim)
        h_temp, _ = self.gru(h_temp)
        h_temp = h_temp[:, -1, :].view(B, N, self.hidden_dim)
        
        h_out = torch.cat([h_spatial, h_temp], dim=-1)
        pred = self.output_proj(h_out)
        return F.softplus(pred)


class StaticGAT(nn.Module):
    def __init__(self, num_nodes, time_feat_dim=7, hidden_dim=64,
                 num_layers=2, num_heads=4, dropout=0.2, horizon=5):
        super().__init__()
        self.name = "Static GAT"
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        self.input_proj = nn.Linear(2 + time_feat_dim, hidden_dim)
        
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        self.gru = nn.GRU(hidden_dim, hidden_dim, 2, batch_first=True, dropout=dropout)
        
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon),
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, y_hist, m_hist, time_features, ages, station_features, provider_ids, adj):
        B, N, T = y_hist.shape
        H, D = self.num_heads, self.head_dim
        
        if time_features.dim() == 2:
            time_features = time_features.unsqueeze(0).expand(B, -1, -1)
        
        y = y_hist.unsqueeze(-1)
        m = m_hist.unsqueeze(-1)
        time_exp = time_features.unsqueeze(1).expand(-1, N, -1, -1)
        h = torch.cat([y, m, time_exp], dim=-1)
        h = self.input_proj(h)
        
        h_spatial = h[:, :, -1, :]
        
        Q = self.W_q(h_spatial).view(B, N, H, D).transpose(1, 2)
        K = self.W_k(h_spatial).view(B, N, H, D).transpose(1, 2)
        V = self.W_v(h_spatial).view(B, N, H, D).transpose(1, 2)
        
        attn = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(D)
        mask = (adj == 0).unsqueeze(0).unsqueeze(0)
        attn = attn.masked_fill(mask, -1e9)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, N, self.hidden_dim)
        out = self.out_proj(out)
        h_spatial = self.layer_norm(h_spatial + out)
        
        h_temp = h.view(B * N, T, self.hidden_dim)
        h_temp, _ = self.gru(h_temp)
        h_temp = h_temp[:, -1, :].view(B, N, self.hidden_dim)
        
        h_out = torch.cat([h_spatial, h_temp], dim=-1)
        pred = self.output_proj(h_out)
        return F.softplus(pred)


# =============================================================================
# Training and Evaluation
# =============================================================================

def train_neural_model(model, train_loader, val_loader, device, station_features, 
                       provider_ids, adj, epochs=50, lr=0.001, patience=15):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    best_mae = float('inf')
    patience_counter = 0
    best_state = None
    
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            y_hist = batch['y_hist'].to(device)
            m_hist = batch['m_hist'].to(device)
            time_hist = batch['time_hist'].to(device)
            y_target = batch['y_target'].to(device)
            m_target = batch['m_target'].to(device)
            ages = batch['ages'].to(device)
            
            optimizer.zero_grad()
            pred = model(y_hist, m_hist, time_hist, ages, station_features, provider_ids, adj)
            
            loss = ((pred - y_target) ** 2 * m_target).sum() / (m_target.sum() + 1e-8)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        
        # Validation
        model.eval()
        val_preds, val_targets, val_masks = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                y_hist = batch['y_hist'].to(device)
                m_hist = batch['m_hist'].to(device)
                time_hist = batch['time_hist'].to(device)
                y_target = batch['y_target'].to(device)
                m_target = batch['m_target'].to(device)
                ages = batch['ages'].to(device)
                
                pred = model(y_hist, m_hist, time_hist, ages, station_features, provider_ids, adj)
                val_preds.append(pred.cpu())
                val_targets.append(y_target.cpu())
                val_masks.append(m_target.cpu())
        
        preds = torch.cat(val_preds).reshape(-1)
        targets = torch.cat(val_targets).reshape(-1)
        masks = torch.cat(val_masks).reshape(-1)
        valid = masks > 0
        mae = (preds[valid] - targets[valid]).abs().mean().item()
        
        scheduler.step(mae)
        
        if mae < best_mae - 0.001:
            best_mae = mae
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            break
    
    if best_state:
        model.load_state_dict(best_state)
    return model


def comprehensive_baseline_eval(model, test_loader, device, station_features,
                                 provider_ids, adj, window_days=14, is_simple=False):
    """Comprehensive evaluation with all metrics."""
    
    window_hours = window_days * 24
    
    all_data = {'pred': [], 'target': [], 'mask': [], 'ages_hours': []}
    
    if not is_simple:
        model.eval()
    
    with torch.no_grad():
        for batch in test_loader:
            y_hist = batch['y_hist'].to(device)
            m_hist = batch['m_hist'].to(device)
            time_hist = batch['time_hist'].to(device)
            y_target = batch['y_target'].to(device)
            m_target = batch['m_target'].to(device)
            ages = batch['ages'].to(device)
            
            if is_simple:
                pred = model.predict(y_hist, m_hist)
            else:
                pred = model(y_hist, m_hist, time_hist, ages, station_features, provider_ids, adj)
            
            all_data['pred'].append(pred.cpu())
            all_data['target'].append(y_target.cpu())
            all_data['mask'].append(m_target.cpu())
            all_data['ages_hours'].append((ages * 24 * 365.25).cpu())
    
    # Concatenate
    for k in all_data:
        all_data[k] = torch.cat(all_data[k], dim=0)
    
    # Flatten
    B, N, H = all_data['target'].shape
    pred = all_data['pred'].reshape(-1)
    target = all_data['target'].reshape(-1)
    mask = all_data['mask'].reshape(-1)
    ages_expanded = all_data['ages_hours'].unsqueeze(-1).expand(B, N, H).reshape(-1)
    
    valid = mask > 0
    positive = (target > 0) & valid
    cold_start = (ages_expanded < window_hours) & valid
    cold_start_positive = cold_start & (target > 0)
    post_cold = (ages_expanded >= window_hours) & valid
    
    metrics = {}
    
    # 1. Overall
    if valid.sum() > 0:
        metrics['overall_mae'] = (pred[valid] - target[valid]).abs().mean().item()
        metrics['overall_rmse'] = ((pred[valid] - target[valid]) ** 2).mean().sqrt().item()
    
    # 2. Cold-start all
    if cold_start.sum() > 0:
        metrics['cold_start_mae'] = (pred[cold_start] - target[cold_start]).abs().mean().item()
        metrics['cold_start_count'] = int(cold_start.sum().item())
    
    # 3. Post cold-start
    if post_cold.sum() > 0:
        metrics['post_cold_start_mae'] = (pred[post_cold] - target[post_cold]).abs().mean().item()
    
    # 4. Positive-only
    if positive.sum() > 0:
        metrics['positive_mae'] = (pred[positive] - target[positive]).abs().mean().item()
        metrics['positive_count'] = int(positive.sum().item())
    
    # 5. Cold-start positive (KEY METRIC!)
    if cold_start_positive.sum() > 0:
        metrics['cold_start_positive_mae'] = (pred[cold_start_positive] - target[cold_start_positive]).abs().mean().item()
        metrics['cold_start_positive_count'] = int(cold_start_positive.sum().item())
    
    # 6. AUPRC
    if valid.sum() > 0:
        try:
            binary_target = (target[valid] > 0).float().numpy()
            # Use pred > 0.5 as pseudo-probability
            binary_pred = (pred[valid] / (pred[valid].max() + 1e-8)).numpy()
            metrics['auprc'] = average_precision_score(binary_target, binary_pred)
        except:
            pass
    
    return metrics


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 70)
    print("   BASELINE COMPARISON v3")
    print("   (Comprehensive: Overall, Positive-only, Cold-start Positive)")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Load data
    print("\nLoading v4 data...")
    data_path = f"{PROJECT_ROOT}/data/processed/tensors/data_v4.pt"
    
    if not os.path.exists(data_path):
        print(f"❌ Data not found: {data_path}")
        print("   Run preprocess_v4.py first!")
        return
    
    data = torch.load(data_path, weights_only=False)
    
    Y = data['Y'].numpy()
    M = data['M'].numpy()
    time_features = data['time_features'].numpy()
    time_index = data['time_index']
    station_open_times = data['station_open_times']
    station_features_raw = data['station_features'].numpy()
    provider_ids = data['provider_ids'].long().to(device)
    
    T, N = Y.shape
    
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
    
    print(f"Data: T={T:,}, N={N}")
    print(f"Mask coverage: {M.mean()*100:.2f}%")
    print(f"Positive hours: {(Y > 0).sum():,} ({(Y > 0).sum() / M.sum() * 100:.2f}% of observed)")
    
    # Load adjacency
    adj_path = f"{PROJECT_ROOT}/data/graphs/adjacency_v4.pt"
    if os.path.exists(adj_path):
        adj_data = torch.load(adj_path, weights_only=False)
        adj = adj_data['A_distance'].float().to(device)
    else:
        adj = torch.eye(N).to(device)
    
    # Create datasets
    print("\nCreating datasets...")
    train_ds = EVChargingDatasetV3(Y, M, time_features, time_index, station_open_times, mode='train')
    val_ds = EVChargingDatasetV3(Y, M, time_features, time_index, station_open_times, mode='val')
    test_ds = EVChargingDatasetV3(Y, M, time_features, time_index, station_open_times, mode='test')
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)
    test_loader = DataLoader(test_ds, batch_size=32)
    
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    
    COLD_START_DAYS = 14
    all_results = {}
    
    # =========================================================================
    # Baseline 1: Historical Average
    # =========================================================================
    print("\n" + "=" * 70)
    print("Baseline 1: Historical Average")
    print("=" * 70)
    
    baseline_ha = HistoricalAverage()
    results_ha = comprehensive_baseline_eval(baseline_ha, test_loader, device,
                                              station_features, provider_ids, adj,
                                              COLD_START_DAYS, is_simple=True)
    all_results['Historical Average'] = results_ha
    print(f"  Overall MAE: {results_ha['overall_mae']:.4f}")
    print(f"  Positive MAE: {results_ha.get('positive_mae', 'N/A')}")
    print(f"  Cold-Start Positive MAE: {results_ha.get('cold_start_positive_mae', 'N/A')}")
    
    # =========================================================================
    # Baseline 2: Last Value
    # =========================================================================
    print("\n" + "=" * 70)
    print("Baseline 2: Last Value")
    print("=" * 70)
    
    baseline_lv = LastValue()
    results_lv = comprehensive_baseline_eval(baseline_lv, test_loader, device,
                                              station_features, provider_ids, adj,
                                              COLD_START_DAYS, is_simple=True)
    all_results['Last Value'] = results_lv
    print(f"  Overall MAE: {results_lv['overall_mae']:.4f}")
    print(f"  Positive MAE: {results_lv.get('positive_mae', 'N/A')}")
    print(f"  Cold-Start Positive MAE: {results_lv.get('cold_start_positive_mae', 'N/A')}")
    
    # =========================================================================
    # Baseline 3: LSTM-only
    # =========================================================================
    print("\n" + "=" * 70)
    print("Baseline 3: LSTM-only")
    print("=" * 70)
    
    model_lstm = LSTMOnly(num_nodes=N, time_feat_dim=time_features.shape[1])
    print(f"  Parameters: {sum(p.numel() for p in model_lstm.parameters()):,}")
    
    model_lstm = train_neural_model(model_lstm, train_loader, val_loader, device,
                                     station_features, provider_ids, adj)
    results_lstm = comprehensive_baseline_eval(model_lstm, test_loader, device,
                                                station_features, provider_ids, adj,
                                                COLD_START_DAYS, is_simple=False)
    all_results['LSTM-only'] = results_lstm
    print(f"  Overall MAE: {results_lstm['overall_mae']:.4f}")
    print(f"  Positive MAE: {results_lstm.get('positive_mae', 'N/A')}")
    print(f"  Cold-Start Positive MAE: {results_lstm.get('cold_start_positive_mae', 'N/A')}")
    
    # =========================================================================
    # Baseline 4: Static GCN
    # =========================================================================
    print("\n" + "=" * 70)
    print("Baseline 4: Static GCN")
    print("=" * 70)
    
    model_gcn = StaticGCN(num_nodes=N, time_feat_dim=time_features.shape[1])
    print(f"  Parameters: {sum(p.numel() for p in model_gcn.parameters()):,}")
    
    model_gcn = train_neural_model(model_gcn, train_loader, val_loader, device,
                                    station_features, provider_ids, adj)
    results_gcn = comprehensive_baseline_eval(model_gcn, test_loader, device,
                                               station_features, provider_ids, adj,
                                               COLD_START_DAYS, is_simple=False)
    all_results['Static GCN'] = results_gcn
    print(f"  Overall MAE: {results_gcn['overall_mae']:.4f}")
    print(f"  Positive MAE: {results_gcn.get('positive_mae', 'N/A')}")
    print(f"  Cold-Start Positive MAE: {results_gcn.get('cold_start_positive_mae', 'N/A')}")
    
    # =========================================================================
    # Baseline 5: Static GAT
    # =========================================================================
    print("\n" + "=" * 70)
    print("Baseline 5: Static GAT")
    print("=" * 70)
    
    model_gat = StaticGAT(num_nodes=N, time_feat_dim=time_features.shape[1])
    print(f"  Parameters: {sum(p.numel() for p in model_gat.parameters()):,}")
    
    model_gat = train_neural_model(model_gat, train_loader, val_loader, device,
                                    station_features, provider_ids, adj)
    results_gat = comprehensive_baseline_eval(model_gat, test_loader, device,
                                               station_features, provider_ids, adj,
                                               COLD_START_DAYS, is_simple=False)
    all_results['Static GAT'] = results_gat
    print(f"  Overall MAE: {results_gat['overall_mae']:.4f}")
    print(f"  Positive MAE: {results_gat.get('positive_mae', 'N/A')}")
    print(f"  Cold-Start Positive MAE: {results_gat.get('cold_start_positive_mae', 'N/A')}")
    
    # =========================================================================
    # Load TA-GNN v3 Results
    # =========================================================================
    print("\n" + "=" * 70)
    print("TA-GNN v3 (Our Method)")
    print("=" * 70)
    
    for loss_type in ['mse', 'hurdle']:
        v3_path = f"{PROJECT_ROOT}/checkpoints/tagnn_dynamic_v3_{loss_type}/results_v3.json"
        if os.path.exists(v3_path):
            with open(v3_path, 'r') as f:
                v3_results = json.load(f)
            
            method_name = f"TA-GNN v3 ({loss_type})"
            all_results[method_name] = v3_results['test_metrics']
            print(f"\n  {method_name}:")
            print(f"    Overall MAE: {v3_results['test_metrics'].get('overall_mae', 'N/A')}")
            print(f"    Positive MAE: {v3_results['test_metrics'].get('positive_only_mae', 'N/A')}")
            print(f"    Cold-Start Positive MAE: {v3_results['test_metrics'].get('cold_start_positive_mae', 'N/A')}")
        else:
            print(f"\n  ⚠️ {loss_type} results not found. Run train_tagnn_dynamic_v3.py --loss_type {loss_type}")
    
    # =========================================================================
    # Summary Table
    # =========================================================================
    print("\n" + "=" * 70)
    print("   COMPREHENSIVE COMPARISON TABLE")
    print("=" * 70)
    
    print(f"\n{'Method':<25} {'Overall':<10} {'Positive':<12} {'CS-All':<10} {'CS-Pos':<10}")
    print("-" * 70)
    
    for method, results in all_results.items():
        overall = results.get('overall_mae', float('nan'))
        positive = results.get('positive_mae', results.get('positive_only_mae', float('nan')))
        cs_all = results.get('cold_start_mae', float('nan'))
        cs_pos = results.get('cold_start_positive_mae', float('nan'))
        
        print(f"{method:<25} {overall:<10.4f} {positive:<12.4f} {cs_all:<10.4f} {cs_pos:<10.4f}")
    
    # =========================================================================
    # Key Insight
    # =========================================================================
    print("\n" + "=" * 70)
    print("   KEY INSIGHT")
    print("=" * 70)
    print(f"""
    Metrics explanation:
    - Overall MAE: All observed hours (dominated by zeros)
    - Positive MAE: Only when y > 0 (actual charging activity)
    - CS-All: Cold-start window all hours (first {COLD_START_DAYS} days)
    - CS-Pos: Cold-start positive only (KEY METRIC for cold-start claims!)
    
    The CS-Pos metric tests: "Can we predict demand WHEN IT HAPPENS
    at newly deployed stations?" This is the operationally relevant metric.
    """)
    
    # =========================================================================
    # Save Results
    # =========================================================================
    output_path = f"{PROJECT_ROOT}/results/baseline_comparison_v3.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    def to_python(obj):
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: to_python(v) for k, v in obj.items()}
        return obj
    
    with open(output_path, 'w') as f:
        json.dump(to_python(all_results), f, indent=2)
    
    print(f"\n✅ Results saved to {output_path}")


if __name__ == "__main__":
    main()
