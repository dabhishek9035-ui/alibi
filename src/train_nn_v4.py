import os
import time
import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import average_precision_score, roc_auc_score
from validation import assign_time_folds, evaluate_predictions, CANDIDATE_TYPES, N_FOLDS
from reputation_v4 import compute_nested_reputation_v4

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"


class SwiGLUResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.18):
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


class DualStreamTabularNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 384, n_blocks: int = 4, dropout: float = 0.18):
        super().__init__()
        self.feat_gate = nn.Parameter(torch.zeros(in_dim))
        self.skip_linear = nn.Linear(in_dim, 1)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([SwiGLUResBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        xg = x * (2.0 * torch.sigmoid(self.feat_gate))
        h = self.in_proj(xg)
        for blk in self.blocks:
            h = blk(h)
        return (self.head(h) + 0.25 * self.skip_linear(xg)).squeeze(-1)


def _signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def fit_dual_scaler(X_tr: np.ndarray, seed: int):
    qt = QuantileTransformer(n_quantiles=2000, output_distribution='normal', subsample=120000, random_state=seed)
    X_qt = np.clip(qt.fit_transform(X_tr), -5.0, 5.0).astype(np.float32)

    X_sl = _signed_log1p(X_tr)
    sl_mean = X_sl.mean(axis=0, keepdims=True).astype(np.float32)
    sl_std = np.maximum(X_sl.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
    X_sl_norm = np.clip((X_sl - sl_mean) / sl_std, -8.0, 8.0).astype(np.float32)
    return np.hstack([X_qt, X_sl_norm]), (qt, sl_mean, sl_std)


def apply_dual_scaler(X_q: np.ndarray, scaler_tuple) -> np.ndarray:
    qt, sl_mean, sl_std = scaler_tuple
    X_qt = np.clip(qt.transform(X_q), -5.0, 5.0).astype(np.float32)
    X_sl = _signed_log1p(X_q)
    X_sl_norm = np.clip((X_sl - sl_mean) / sl_std, -8.0, 8.0).astype(np.float32)
    return np.hstack([X_qt, X_sl_norm])


def predict_gpu_tensor(model: nn.Module, X_gpu: torch.Tensor, batch_size: int = 32768) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, X_gpu.shape[0], batch_size):
            out.append(model(X_gpu[start:start + batch_size]).float().cpu())
    return torch.cat(out).numpy()


def train_one_model_gpu_resident(
    X_tr_gpu: torch.Tensor, y_tr_gpu: torch.Tensor,
    X_va_gpu: torch.Tensor | None, y_va_gpu: torch.Tensor | None,
    X_te_gpu: torch.Tensor, device: torch.device,
    pos_weight: float, epochs: int, seed: int, batch_size: int = 2048
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_samples, in_dim = X_tr_gpu.shape
    model = DualStreamTabularNet(in_dim=in_dim, hidden_dim=384, n_blocks=4, dropout=0.18).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1.5e-5)

    pw_t = torch.tensor([pos_weight], dtype=torch.float32, device=device) if pos_weight != 1.0 else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw_t)

    top_snaps = []

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_samples, device=device)
        for start in range(0, n_samples, batch_size):
            idx = perm[start:start + batch_size]
            bx = X_tr_gpu[idx]
            by = y_tr_gpu[idx]
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        if X_va_gpu is not None and y_va_gpu is not None:
            model.eval()
            with torch.no_grad():
                va_logits_t = torch.cat([model(X_va_gpu[s:s + 32768]) for s in range(0, X_va_gpu.shape[0], 32768)])
                va_loss = criterion(va_logits_t, y_va_gpu).item()
            if len(top_snaps) < 3 or va_loss < top_snaps[-1][0]:
                va_logits_np = va_logits_t.cpu().numpy()
                te_logits_np = predict_gpu_tensor(model, X_te_gpu)
                top_snaps.append((va_loss, va_logits_np, te_logits_np, ep + 1))
                top_snaps.sort(key=lambda x: x[0])
                top_snaps = top_snaps[:3]
        else:
            if ep >= epochs - 3:
                te_logits_np = predict_gpu_tensor(model, X_te_gpu)
                top_snaps.append((0.0, None, te_logits_np, ep + 1))

    log_shift = np.log(pos_weight) if pos_weight != 1.0 else 0.0
    te_logits_avg = np.mean([s[2] for s in top_snaps], axis=0) - log_shift
    te_probs = 1.0 / (1.0 + np.exp(-np.clip(te_logits_avg, -30.0, 30.0)))

    if X_va_gpu is not None:
        va_logits_avg = np.mean([s[1] for s in top_snaps], axis=0) - log_shift
        va_probs = 1.0 / (1.0 + np.exp(-np.clip(va_logits_avg, -30.0, 30.0)))
        return va_probs, te_probs, top_snaps[0][3]
    return None, te_probs, epochs


def main():
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"=== Training GPU-Resident DualStreamTabularNet v4 on device={device} ===", flush=True)

    train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    n_tr = len(train_pd)
    n_te = len(test_pd)

    full_origs = np.concatenate([train_pd['nameOrig'].values, test_pd['nameOrig'].values]).astype(np.int64)
    full_dests = np.concatenate([train_pd['nameDest'].values, test_pd['nameDest'].values]).astype(np.int64)
    full_steps = np.concatenate([train_pd['step'].values, test_pd['step'].values]).astype(np.int64)

    X_base = pl.read_parquet(f"{DATA_DIR}/features_v4_base.parquet").to_numpy().astype(np.float32)
    X_base = np.nan_to_num(X_base, nan=0.0, posinf=1e5, neginf=-1e5)
    base_cols = pl.read_parquet(f"{DATA_DIR}/features_v4_base.parquet", n_rows=1).columns
    links_df = pl.read_parquet(f"{DATA_DIR}/graph_links_v4.parquet").to_pandas()

    type_ids_all = X_base[:, base_cols.index('type_id')].astype(np.int8)
    is_np_all = X_base[:, base_cols.index('is_new_pair_24h')].astype(np.int32)
    oh_type = np.eye(5, dtype=np.float32)[type_ids_all][:, :3]

    folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
    cand_tr = train_pd['type'].isin(CANDIDATE_TYPES).values
    cand_te = test_pd['type'].isin(CANDIDATE_TYPES).values
    y_tr = train_pd['isFraud'].values.astype(np.float32)

    fold_rep = {
        f: compute_nested_reputation_v4(full_origs, full_dests, full_steps, type_ids_all, is_np_all, links_df, y_tr, folds, outer_val_fold=f)
        for f in range(N_FOLDS)
    }
    full_rep = compute_nested_reputation_v4(full_origs, full_dests, full_steps, type_ids_all, is_np_all, links_df, y_tr, folds, outer_val_fold=None)

    def get_raw_X(rep_mat, mask_bool, is_test=False):
        if not is_test:
            return np.hstack([X_base[:n_tr][mask_bool], rep_mat[:n_tr][mask_bool], oh_type[:n_tr][mask_bool]])
        else:
            return np.hstack([X_base[n_tr:][mask_bool], rep_mat[n_tr:][mask_bool], oh_type[n_tr:][mask_bool]])

    oof_cal = np.zeros(n_tr, dtype=np.float64)
    te_cal_cv = np.zeros(n_te, dtype=np.float64)
    oof_spw = np.zeros(n_tr, dtype=np.float64)
    te_spw_cv = np.zeros(n_te, dtype=np.float64)
    best_eps_cal, best_eps_spw = [], []

    for f in range(N_FOLDS):
        ft0 = time.time()
        tr_m = (folds != f) & cand_tr
        va_m = (folds == f) & cand_tr

        X_tr_s, scaler = fit_dual_scaler(get_raw_X(fold_rep[f], tr_m, False), seed=100 + f)
        X_va_s = apply_dual_scaler(get_raw_X(fold_rep[f], va_m, False), scaler)
        X_te_s = apply_dual_scaler(get_raw_X(fold_rep[f], cand_te, True), scaler)

        X_tr_gpu = torch.from_numpy(X_tr_s).to(device)
        y_tr_gpu = torch.from_numpy(y_tr[tr_m]).to(device)
        X_va_gpu = torch.from_numpy(X_va_s).to(device)
        y_va_gpu = torch.from_numpy(y_tr[va_m]).to(device)
        X_te_gpu = torch.from_numpy(X_te_s).to(device)

        vp1, tp1, ep1 = train_one_model_gpu_resident(X_tr_gpu, y_tr_gpu, X_va_gpu, y_va_gpu, X_te_gpu, device, pos_weight=1.0, epochs=16, seed=3100 + f)
        oof_cal[va_m] = vp1
        te_cal_cv[cand_te] += tp1 / N_FOLDS
        best_eps_cal.append(ep1)

        vp2, tp2, ep2 = train_one_model_gpu_resident(X_tr_gpu, y_tr_gpu, X_va_gpu, y_va_gpu, X_te_gpu, device, pos_weight=5.0, epochs=16, seed=3200 + f)
        oof_spw[va_m] = vp2
        te_spw_cv[cand_te] += tp2 / N_FOLDS
        best_eps_spw.append(ep2)

        del X_tr_gpu, y_tr_gpu, X_va_gpu, y_va_gpu, X_te_gpu
        torch.cuda.empty_cache()

        fm = folds == f
        print(f"  Fold {f} ({time.time()-ft0:.1f}s): NN_Cal PR={average_precision_score(y_tr[fm], oof_cal[fm]):.6f} ROC={roc_auc_score(y_tr[fm], oof_cal[fm]):.8f} | NN_SPW PR={average_precision_score(y_tr[fm], oof_spw[fm]):.6f} ROC={roc_auc_score(y_tr[fm], oof_spw[fm]):.8f}", flush=True)

    np.save(f"{OUT_DIR}/oof_nn_v4_cal.npy", oof_cal)
    np.save(f"{OUT_DIR}/oof_nn_v4_spw.npy", oof_spw)

    print("\n--- Full-Train 2-Seed Retraining for DualStreamTabularNet v4 ---", flush=True)
    X_ft_s, ft_scaler = fit_dual_scaler(get_raw_X(full_rep, cand_tr, False), seed=777)
    X_ft_te_s = apply_dual_scaler(get_raw_X(full_rep, cand_te, True), ft_scaler)

    X_ft_gpu = torch.from_numpy(X_ft_s).to(device)
    y_ft_gpu = torch.from_numpy(y_tr[cand_tr]).to(device)
    X_ft_te_gpu = torch.from_numpy(X_ft_te_s).to(device)

    ep_ft_cal = max(int(np.round(np.mean(best_eps_cal))) + 1, 12)
    ep_ft_spw = max(int(np.round(np.mean(best_eps_spw))) + 1, 12)

    te_cal_ft = np.zeros(n_te, dtype=np.float64)
    te_spw_ft = np.zeros(n_te, dtype=np.float64)
    for sd in [3301, 3302]:
        _, tpc, _ = train_one_model_gpu_resident(X_ft_gpu, y_ft_gpu, None, None, X_ft_te_gpu, device, pos_weight=1.0, epochs=ep_ft_cal, seed=sd)
        te_cal_ft[cand_te] += tpc / 2.0
        _, tps, _ = train_one_model_gpu_resident(X_ft_gpu, y_ft_gpu, None, None, X_ft_te_gpu, device, pos_weight=5.0, epochs=ep_ft_spw, seed=sd + 50)
        te_spw_ft[cand_te] += tps / 2.0

    del X_ft_gpu, y_ft_gpu, X_ft_te_gpu
    torch.cuda.empty_cache()

    te_cal = 0.50 * te_cal_cv + 0.50 * te_cal_ft
    te_spw = 0.50 * te_spw_cv + 0.50 * te_spw_ft

    evaluate_predictions(train_pd, oof_cal, folds, label="nn_v4_cal (DualStream SwiGLU + Skip + Rep v4)")
    evaluate_predictions(train_pd, oof_spw, folds, label="nn_v4_spw (DualStream SwiGLU Tail-Recall)")

    np.save(f"{OUT_DIR}/test_nn_v4_cal.npy", te_cal)
    np.save(f"{OUT_DIR}/test_nn_v4_spw.npy", te_spw)
    print(f"Finished GPU-Resident DualStreamTabularNet v4 in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
