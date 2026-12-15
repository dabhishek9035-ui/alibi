import os
import time
import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import average_precision_score, roc_auc_score
from validation import assign_time_folds, evaluate_predictions, CANDIDATE_TYPES, N_FOLDS

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"
os.makedirs(OUT_DIR, exist_ok=True)


class ResGatedBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc_gate = nn.Linear(dim, dim * 2)
        self.drop = nn.Dropout(dropout)
        self.fc_out = nn.Linear(dim, dim)

    def forward(self, x):
        h = self.norm(x)
        u, v = self.fc_gate(h).chunk(2, dim=-1)
        h = u * torch.nn.functional.silu(v)
        h = self.drop(h)
        return x + self.fc_out(h)


class TabularResNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, n_blocks: int = 3, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([ResGatedBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1)


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training TabularResNet (SwiGLU) on device={device}", flush=True)

    train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    n_train = len(train_pd)

    X_all = pl.read_parquet(f"{DATA_DIR}/features_v2.parquet").to_numpy().astype(np.float32)
    X_all = np.nan_to_num(X_all, nan=0.0, posinf=1e5, neginf=-1e5)

    # Add one-hot for type_id (col 0 is type_id: 0, 1, 2)
    t_col = X_all[:, 0].astype(np.int32)
    oh = np.eye(5, dtype=np.float32)[t_col]
    X_all_raw = np.hstack([X_all, oh])

    X_tr_raw = X_all_raw[:n_train]
    X_te_raw = X_all_raw[n_train:]

    folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
    cand_mask = train_pd['type'].isin(CANDIDATE_TYPES).values
    cand_te_mask = test_pd['type'].isin(CANDIDATE_TYPES).values
    y_all = train_pd['isFraud'].values.astype(np.float32)

    oof_nn = np.zeros(n_train, dtype=np.float64)
    test_nn = np.zeros(len(test_pd), dtype=np.float64)

    X_te_cand_raw = X_te_raw[cand_te_mask]

    for f in range(N_FOLDS):
        f_t0 = time.time()
        tr_idx = (folds != f) & cand_mask
        va_idx = (folds == f) & cand_mask

        # Fit Rank-Gauss QuantileTransformer strictly on training fold!
        qt = QuantileTransformer(n_quantiles=2000, output_distribution='normal', subsample=100000, random_state=42 + f)
        X_tr_s = qt.fit_transform(X_tr_raw[tr_idx]).astype(np.float32)
        X_va_s = qt.transform(X_tr_raw[va_idx]).astype(np.float32)
        X_te_s = qt.transform(X_te_cand_raw).astype(np.float32)

        y_tr = y_all[tr_idx]
        y_va = y_all[va_idx]

        tr_ds = TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr))
        tr_loader = DataLoader(tr_ds, batch_size=2048, shuffle=True, drop_last=False)

        model = TabularResNet(in_dim=X_tr_s.shape[1], hidden_dim=256, n_blocks=3, dropout=0.15).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
        epochs = 14
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)
        criterion = nn.BCEWithLogitsLoss()

        best_loss = 1e9
        best_va_preds = None
        best_state = None

        X_va_t = torch.from_numpy(X_va_s).to(device)
        y_va_t = torch.from_numpy(y_va).to(device)

        for ep in range(epochs):
            model.train()
            for bx, by in tr_loader:
                bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
            scheduler.step()

            model.eval()
            with torch.no_grad():
                va_logits = []
                for start in range(0, len(X_va_t), 8192):
                    va_logits.append(model(X_va_t[start:start+8192]))
                va_logits = torch.cat(va_logits)
                va_loss = criterion(va_logits, y_va_t).item()
                if va_loss < best_loss:
                    best_loss = va_loss
                    best_va_preds = torch.sigmoid(va_logits).cpu().numpy()
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        oof_nn[va_idx] = best_va_preds
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        X_te_t = torch.from_numpy(X_te_s).to(device)
        with torch.no_grad():
            te_logits = []
            for start in range(0, len(X_te_t), 8192):
                te_logits.append(model(X_te_t[start:start+8192]))
            te_preds = torch.sigmoid(torch.cat(te_logits)).cpu().numpy()
        test_nn[cand_te_mask] += te_preds / N_FOLDS

        f_m = folds == f
        print(f"  Fold {f}: best_logloss={best_loss:.6f} | PR-AUC={average_precision_score(y_all[f_m], oof_nn[f_m]):.8f} | ROC-AUC={roc_auc_score(y_all[f_m], oof_nn[f_m]):.10f} ({time.time()-f_t0:.1f}s)", flush=True)

    evaluate_predictions(train_pd, oof_nn, folds, label="v2_nn_resnet_swiglu (Rank-Gauss PyTorch GPU)")
    np.save(f"{OUT_DIR}/oof_nn_v2.npy", oof_nn)
    np.save(f"{OUT_DIR}/test_nn_v2.npy", test_nn)
    print(f"Total TabularResNet GPU elapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
