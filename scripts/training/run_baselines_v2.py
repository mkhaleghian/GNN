"""
Baseline Comparison v2 for TA-GNN Paper

Uses v4 data (correct mask) and time-relative cold-start evaluation.

Baselines:
1. Historical Average
2. Last Value (Persistence)
3. LSTM-only (no graph)
4. Static GCN
5. Static GAT
6. TA-GNN Dynamic v2 (our method)

Usage:
    python scripts/training/run_baselines_v2.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import math

PROJECT_ROOT = os.environ.get('EV_GNN_ROOT', '/home/jovyan/GNN')


# =============================================================================
# Dataset (v2 with time-varying age)
# =============================================================================

class EVChargingDatasetV2(Dataset):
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
    
    def predict(self, y_hist):
        B, N, T = y_hist.shape
        mean_val = y_hist.mean(dim=2, keepdim=True)
        return mean_val.expand(B, N, 5)


class LastValue:
    def __init__(self):
        self.name = "Last Value"
    
    def predict(self, y_hist):
        B, N, T = y_hist.shape
        return y_hist[:, :, -1:].expand(B, N, 5)


class LSTMOnly(nn.Module):
    def __init__(self, num_nodes, time_feat_dim=7, hidden_dim=64, 
                 num_layers=2, dropout=0.2, horizon=5):
        super().__init__()
        self.name = "LSTM-only"
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        
        self.input_proj = nn.Linear(1 + time_feat_dim, hidden_dim)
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
        
        x = y_hist.unsqueeze(-1)
        time_exp = time_features.unsqueeze(1).expand(-1, N, -1, -1)
        h = torch.cat([x, time_exp], dim=-1)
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
        
        self.input_proj = nn.Linear(1 + time_feat_dim, hidden_dim)
        
        self.gcn_layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)
        ])
        self.gcn_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        self.gru = nn.GRU(hidden_dim, hidden_dim, 2, batch_first=True, 
                         dropout=dropout)
        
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
        
        x = y_hist.unsqueeze(-1)
        time_exp = time_features.unsqueeze(1).expand(-1, N, -1, -1)
        h = torch.cat([x, time_exp], dim=-1)
        h = self.input_proj(h)
        
        # GCN on last step
        h_spatial = h[:, :, -1, :]
        for gcn, norm in zip(self.gcn_layers, self.gcn_norms):
            h_agg = torch.matmul(adj, h_spatial)
            h_agg = gcn(h_agg)
            h_agg = F.relu(h_agg)
            h_agg = self.dropout(h_agg)
            h_spatial = norm(h_spatial + h_agg)
        
        # Temporal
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
        
        self.input_proj = nn.Linear(1 + time_feat_dim, hidden_dim)
        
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
        
        x = y_hist.unsqueeze(-1)
        time_exp = time_features.unsqueeze(1).expand(-1, N, -1, -1)
        h = torch.cat([x, time_exp], dim=-1)
        h = self.input_proj(h)
        
        # GAT on last step
        h_spatial = h[:, :, -1, :]
        
        Q = self.W_q(h_spatial).view(B, N, H, D).transpose(1, 2)
        K = self.W_k(h_spatial).view(B, N, H, D).transpose(1, 2)
        V = self.W_v(h_spatial).view(B, N, H, D).transpose(1, 2)
        
        attn = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(D)
        
        # Hard mask (standard GAT)
        mask = (adj == 0).unsqueeze(0).unsqueeze(0)
        attn = attn.masked_fill(mask, -1e9)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, N, self.hidden_dim)
        out = self.out_proj(out)
        h_spatial = self.layer_norm(h_spatial + out)
        
        # Temporal
        h_temp = h.view(B * N, T, self.hidden_dim)
        h_temp, _ = self.gru(h_temp)
        h_temp = h_temp[:, -1, :].view(B, N, self.hidden_dim)
        
        h_out = torch.cat([h_spatial, h_temp], dim=-1)
        pred = self.output_proj(h_out)
        return F.softplus(pred)


# =============================================================================
# Training and Evaluation
# =============================================================================

def train_model(model, train_loader, val_loader, device, station_features, 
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
    return model, best_mae


def evaluate_with_cold_start_windows(model, test_loader, device, station_features,
                                      provider_ids, adj, window_days=14):
    """Evaluate with proper time-relative cold-start windows."""
    
    model.eval() if hasattr(model, 'eval') else None
    
    window_hours = window_days * 24
    
    results = {
        'overall': {'p': [], 't': [], 'm': []},
        'cold_start_window': {'p': [], 't': [], 'm': []},
        'post_cold_start': {'p': [], 't': [], 'm': []},
    }
    
    with torch.no_grad():
        for batch in test_loader:
            y_hist = batch['y_hist'].to(device)
            m_hist = batch['m_hist'].to(device)
            time_hist = batch['time_hist'].to(device)
            y_target = batch['y_target'].to(device)
            m_target = batch['m_target'].to(device)
            ages = batch['ages'].to(device)
            
            if hasattr(model, 'forward'):
                pred = model(y_hist, m_hist, time_hist, ages, station_features, provider_ids, adj)
            else:
                pred = model.predict(y_hist)
            
            # Ages in hours
            ages_hours = ages * 24 * 365.25
            
            # Cold-start mask
            cs_mask = (ages_hours < window_hours).unsqueeze(-1).expand_as(m_target)
            
            results['overall']['p'].append(pred.cpu())
            results['overall']['t'].append(y_target.cpu())
            results['overall']['m'].append(m_target.cpu())
            
            results['cold_start_window']['p'].append(pred.cpu())
            results['cold_start_window']['t'].append(y_target.cpu())
            results['cold_start_window']['m'].append((m_target * cs_mask.float()).cpu())
            
            results['post_cold_start']['p'].append(pred.cpu())
            results['post_cold_start']['t'].append(y_target.cpu())
            results['post_cold_start']['m'].append((m_target * (~cs_mask).float()).cpu())
    
    metrics = {}
    for key, data in results.items():
        p = torch.cat(data['p']).reshape(-1)
        t = torch.cat(data['t']).reshape(-1)
        m = torch.cat(data['m']).reshape(-1)
        valid = m > 0
        if valid.sum() > 0:
            metrics[f'{key}_mae'] = (p[valid] - t[valid]).abs().mean().item()
            metrics[f'{key}_rmse'] = ((p[valid] - t[valid]) ** 2).mean().sqrt().item()
            metrics[f'{key}_count'] = int(valid.sum().item())
    
    return metrics


def evaluate_simple_baseline(baseline, test_loader, device, window_days=14):
    """Evaluate simple baseline with cold-start windows."""
    window_hours = window_days * 24
    
    results = {
        'overall': {'p': [], 't': [], 'm': []},
        'cold_start_window': {'p': [], 't': [], 'm': []},
        'post_cold_start': {'p': [], 't': [], 'm': []},
    }
    
    for batch in test_loader:
        y_hist = batch['y_hist'].to(device)
        y_target = batch['y_target'].to(device)
        m_target = batch['m_target'].to(device)
        ages = batch['ages'].to(device)
        
        pred = baseline.predict(y_hist)
        
        ages_hours = ages * 24 * 365.25
        cs_mask = (ages_hours < window_hours).unsqueeze(-1).expand_as(m_target)
        
        results['overall']['p'].append(pred.cpu())
        results['overall']['t'].append(y_target.cpu())
        results['overall']['m'].append(m_target.cpu())
        
        results['cold_start_window']['p'].append(pred.cpu())
        results['cold_start_window']['t'].append(y_target.cpu())
        results['cold_start_window']['m'].append((m_target * cs_mask.float()).cpu())
        
        results['post_cold_start']['p'].append(pred.cpu())
        results['post_cold_start']['t'].append(y_target.cpu())
        results['post_cold_start']['m'].append((m_target * (~cs_mask).float()).cpu())
    
    metrics = {}
    for key, data in results.items():
        p = torch.cat(data['p']).reshape(-1)
        t = torch.cat(data['t']).reshape(-1)
        m = torch.cat(data['m']).reshape(-1)
        valid = m > 0
        if valid.sum() > 0:
            metrics[f'{key}_mae'] = (p[valid] - t[valid]).abs().mean().item()
            metrics[f'{key}_rmse'] = ((p[valid] - t[valid]) ** 2).mean().sqrt().item()
            metrics[f'{key}_count'] = int(valid.sum().item())
    
    return metrics


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 70)
    print("   BASELINE COMPARISON v2 (Correct Mask + Time-Relative Cold-Start)")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Load v4 data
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
    station_features = data['station_features'].float().to(device)
    provider_ids = data['provider_ids'].long().to(device)
    
    T, N = Y.shape
    print(f"Data: T={T:,}, N={N}")
    print(f"Mask coverage: {M.mean()*100:.2f}%")
    
    # Load adjacency
    adj_path = f"{PROJECT_ROOT}/data/graphs/adjacency_v4.pt"
    if os.path.exists(adj_path):
        adj_data = torch.load(adj_path, weights_only=False)
        adj = adj_data['A_distance'].float().to(device)
    else:
        adj = torch.eye(N).to(device)
    
    # Create datasets
    print("\nCreating datasets...")
    train_ds = EVChargingDatasetV2(Y, M, time_features, time_index, station_open_times, mode='train')
    val_ds = EVChargingDatasetV2(Y, M, time_features, time_index, station_open_times, mode='val')
    test_ds = EVChargingDatasetV2(Y, M, time_features, time_index, station_open_times, mode='test')
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)
    test_loader = DataLoader(test_ds, batch_size=32)
    
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    
    all_results = {}
    COLD_START_DAYS = 14
    
    # =========================================================================
    # Baseline 1: Historical Average
    # =========================================================================
    print("\n" + "=" * 70)
    print("Baseline 1: Historical Average")
    print("=" * 70)
    
    baseline_ha = HistoricalAverage()
    results_ha = evaluate_simple_baseline(baseline_ha, test_loader, device, COLD_START_DAYS)
    all_results['Historical Average'] = results_ha
    print(f"  Overall MAE: {results_ha['overall_mae']:.4f}")
    print(f"  Cold-Start Window MAE: {results_ha.get('cold_start_window_mae', 'N/A')}")
    
    # =========================================================================
    # Baseline 2: Last Value
    # =========================================================================
    print("\n" + "=" * 70)
    print("Baseline 2: Last Value")
    print("=" * 70)
    
    baseline_lv = LastValue()
    results_lv = evaluate_simple_baseline(baseline_lv, test_loader, device, COLD_START_DAYS)
    all_results['Last Value'] = results_lv
    print(f"  Overall MAE: {results_lv['overall_mae']:.4f}")
    print(f"  Cold-Start Window MAE: {results_lv.get('cold_start_window_mae', 'N/A')}")
    
    # =========================================================================
    # Baseline 3: LSTM-only
    # =========================================================================
    print("\n" + "=" * 70)
    print("Baseline 3: LSTM-only")
    print("=" * 70)
    
    model_lstm = LSTMOnly(num_nodes=N, time_feat_dim=time_features.shape[1])
    print(f"  Parameters: {sum(p.numel() for p in model_lstm.parameters()):,}")
    
    model_lstm, _ = train_model(model_lstm, train_loader, val_loader, device,
                                 station_features, provider_ids, adj)
    results_lstm = evaluate_with_cold_start_windows(model_lstm, test_loader, device,
                                                     station_features, provider_ids, adj, COLD_START_DAYS)
    all_results['LSTM-only'] = results_lstm
    print(f"  Overall MAE: {results_lstm['overall_mae']:.4f}")
    print(f"  Cold-Start Window MAE: {results_lstm.get('cold_start_window_mae', 'N/A')}")
    
    # =========================================================================
    # Baseline 4: Static GCN
    # =========================================================================
    print("\n" + "=" * 70)
    print("Baseline 4: Static GCN")
    print("=" * 70)
    
    model_gcn = StaticGCN(num_nodes=N, time_feat_dim=time_features.shape[1])
    print(f"  Parameters: {sum(p.numel() for p in model_gcn.parameters()):,}")
    
    model_gcn, _ = train_model(model_gcn, train_loader, val_loader, device,
                                station_features, provider_ids, adj)
    results_gcn = evaluate_with_cold_start_windows(model_gcn, test_loader, device,
                                                    station_features, provider_ids, adj, COLD_START_DAYS)
    all_results['Static GCN'] = results_gcn
    print(f"  Overall MAE: {results_gcn['overall_mae']:.4f}")
    print(f"  Cold-Start Window MAE: {results_gcn.get('cold_start_window_mae', 'N/A')}")
    
    # =========================================================================
    # Baseline 5: Static GAT
    # =========================================================================
    print("\n" + "=" * 70)
    print("Baseline 5: Static GAT")
    print("=" * 70)
    
    model_gat = StaticGAT(num_nodes=N, time_feat_dim=time_features.shape[1])
    print(f"  Parameters: {sum(p.numel() for p in model_gat.parameters()):,}")
    
    model_gat, _ = train_model(model_gat, train_loader, val_loader, device,
                                station_features, provider_ids, adj)
    results_gat = evaluate_with_cold_start_windows(model_gat, test_loader, device,
                                                    station_features, provider_ids, adj, COLD_START_DAYS)
    all_results['Static GAT'] = results_gat
    print(f"  Overall MAE: {results_gat['overall_mae']:.4f}")
    print(f"  Cold-Start Window MAE: {results_gat.get('cold_start_window_mae', 'N/A')}")
    
    # =========================================================================
    # Load TA-GNN v2 Results
    # =========================================================================
    print("\n" + "=" * 70)
    print("TA-GNN Dynamic v2 (Our Method)")
    print("=" * 70)
    
    v2_results_path = f"{PROJECT_ROOT}/checkpoints/tagnn_dynamic_v2/results_v2.json"
    if os.path.exists(v2_results_path):
        with open(v2_results_path, 'r') as f:
            v2_results = json.load(f)
        
        all_results['TA-GNN v2 (Ours)'] = {
            'overall_mae': v2_results['test']['mae'],
            'overall_rmse': v2_results['test']['rmse'],
            **v2_results.get('cold_start_metrics', {})
        }
        print(f"  Overall MAE: {v2_results['test']['mae']:.4f}")
        print(f"  Cold-Start Window MAE: {v2_results.get('cold_start_metrics', {}).get('cold_start_window_mae', 'N/A')}")
    else:
        print("  ⚠️ Run train_tagnn_dynamic_v2.py first!")
    
    # =========================================================================
    # Summary Table
    # =========================================================================
    print("\n" + "=" * 70)
    print("   COMPARISON TABLE (v2 - Correct Evaluation)")
    print("=" * 70)
    
    print(f"\n{'Method':<25} {'Overall MAE':<15} {'Cold-Start Window':<20} {'Post Cold-Start':<15}")
    print("-" * 80)
    
    for method, results in all_results.items():
        overall = results.get('overall_mae', float('nan'))
        cs = results.get('cold_start_window_mae', float('nan'))
        post_cs = results.get('post_cold_start_mae', float('nan'))
        print(f"{method:<25} {overall:<15.4f} {cs:<20.4f} {post_cs:<15.4f}")
    
    # =========================================================================
    # Save Results
    # =========================================================================
    output_path = f"{PROJECT_ROOT}/results/baseline_comparison_v2.json"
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
