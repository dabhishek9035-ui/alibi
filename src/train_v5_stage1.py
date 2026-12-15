import argparse
import os
import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
import xgboost as xgb
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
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


class DualStreamTabularNetV5(nn.Module):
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


def train_nn_gpu_resident(X_tr_gpu, y_tr_gpu, X_va_gpu, y_va_gpu, X_te_gpu, device, epochs: int, seed: int, batch_size: int = 2048):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_samples, in_dim = X_tr_gpu.shape
    model = DualStreamTabularNetV5(in_dim=in_dim, hidden_dim=384, n_blocks=4, dropout=0.18).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1.5e-5)
    criterion = nn.BCEWithLogitsLoss()

    top_snaps = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_samples, device=device)
        for start in range(0, n_samples, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(X_tr_gpu[idx]), y_tr_gpu[idx])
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

    te_logits_avg = np.mean([s[2] for s in top_snaps], axis=0)
    te_probs = 1.0 / (1.0 + np.exp(-np.clip(te_logits_avg, -30.0, 30.0)))
    if X_va_gpu is not None:
        va_logits_avg = np.mean([s[1] for s in top_snaps], axis=0)
        va_probs = 1.0 / (1.0 + np.exp(-np.clip(va_logits_avg, -30.0, 30.0)))
        return va_probs, te_probs, top_snaps[0][3]
    return None, te_probs, epochs


def run_cpu_models(train_pd, test_pd, folds, cand_tr, cand_te, y_tr, X_base, fold_rep, full_rep):
    t0 = time.time()
    n_tr, n_te = len(train_pd), len(test_pd)

    def get_X(rep_mat, mask_bool, is_test=False):
        if not is_test:
            return np.hstack([X_base[:n_tr][mask_bool], rep_mat[:n_tr][mask_bool]])
        else:
            return np.hstack([X_base[n_tr:][mask_bool], rep_mat[n_tr:][mask_bool]])

    uni_params = {
        'objective': 'binary', 'metric': 'binary_logloss', 'learning_rate': 0.025,
        'num_leaves': 63, 'min_child_samples': 25, 'subsample': 0.85, 'subsample_freq': 1,
        'colsample_bytree': 0.70, 'reg_alpha': 0.7, 'reg_lambda': 3.0, 'n_jobs': 8,
        'random_state': 5100, 'verbose': -1,
    }

    # 1. lgb_v5_spec
    if os.path.exists(f"{OUT_DIR}/oof_lgb_v5_spec.npy") and os.path.exists(f"{OUT_DIR}/test_lgb_v5_spec.npy"):
        print("\nSkipping lgb_v5_spec (already saved)", flush=True)
    else:
        print("\n--- Training lgb_v5_spec (326 Features) ---", flush=True)
        oof_spec = np.zeros(n_tr, dtype=np.float64)
        te_spec_cv = np.zeros(n_te, dtype=np.float64)
        te_spec_ft = np.zeros(n_te, dtype=np.float64)
        for t_name, nleaves in [('PAYMENT', 31), ('TRANSFER', 63), ('CASH_OUT', 63)]:
            t_tr_m = (train_pd['type'].values == t_name)
            t_te_m = (test_pd['type'].values == t_name)
            p_t = {**uni_params, 'num_leaves': nleaves, 'min_child_samples': 20, 'random_state': 5110}
            b_iters = []
            for f in range(N_FOLDS):
                tr_m, va_m = (folds != f) & t_tr_m, (folds == f) & t_tr_m
                X_tr_f, X_va_f, X_te_f = get_X(fold_rep[f], tr_m, False), get_X(fold_rep[f], va_m, False), get_X(fold_rep[f], t_te_m, True)
                dtr = lgb.Dataset(X_tr_f, label=y_tr[tr_m])
                dva = lgb.Dataset(X_va_f, label=y_tr[va_m], reference=dtr)
                bst = lgb.train(p_t, dtr, num_boost_round=2500, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
                b_iters.append(bst.best_iteration)
                oof_spec[va_m] = bst.predict(X_va_f, num_iteration=bst.best_iteration)
                te_spec_cv[t_te_m] += bst.predict(X_te_f, num_iteration=bst.best_iteration) / N_FOLDS

            X_ft_tr, X_ft_te = get_X(full_rep, t_tr_m, False), get_X(full_rep, t_te_m, True)
            for sd in [5121, 5122]:
                bf = lgb.train({**p_t, 'random_state': sd}, lgb.Dataset(X_ft_tr, label=y_tr[t_tr_m]), num_boost_round=max(int(np.mean(b_iters) * 1.12), 150))
                te_spec_ft[t_te_m] += bf.predict(X_ft_te) / 2.0
            print(f"  LGB v5 Spec {t_name:8s}: PR={average_precision_score(y_tr[t_tr_m], oof_spec[t_tr_m]):.8f} | ROC={roc_auc_score(y_tr[t_tr_m], oof_spec[t_tr_m]):.10f}", flush=True)

        te_spec = 0.50 * te_spec_cv + 0.50 * te_spec_ft
        evaluate_predictions(train_pd, oof_spec, folds, label="lgb_v5_spec (326 Features)")
        np.save(f"{OUT_DIR}/oof_lgb_v5_spec.npy", oof_spec)
        np.save(f"{OUT_DIR}/test_lgb_v5_spec.npy", te_spec)

    # 2. lgb_v5_uni
    if os.path.exists(f"{OUT_DIR}/oof_lgb_v5_uni.npy") and os.path.exists(f"{OUT_DIR}/test_lgb_v5_uni.npy"):
        print("\nSkipping lgb_v5_uni (already saved)", flush=True)
    else:
        print("\n--- Training lgb_v5_uni (326 Features) ---", flush=True)
        oof_uni = np.zeros(n_tr, dtype=np.float64)
        te_uni_cv = np.zeros(n_te, dtype=np.float64)
        iters_u = []
        for f in range(N_FOLDS):
            tr_m, va_m = (folds != f) & cand_tr, (folds == f) & cand_tr
            X_tr_f, X_va_f, X_te_f = get_X(fold_rep[f], tr_m, False), get_X(fold_rep[f], va_m, False), get_X(fold_rep[f], cand_te, True)
            dtr = lgb.Dataset(X_tr_f, label=y_tr[tr_m])
            dva = lgb.Dataset(X_va_f, label=y_tr[va_m], reference=dtr)
            bst = lgb.train(uni_params, dtr, num_boost_round=2500, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
            iters_u.append(bst.best_iteration)
            oof_uni[va_m] = bst.predict(X_va_f, num_iteration=bst.best_iteration)
            te_uni_cv[cand_te] += bst.predict(X_te_f, num_iteration=bst.best_iteration) / N_FOLDS
            fm = folds == f
            print(f"  Fold {f}: iter={bst.best_iteration:4d} | PR={average_precision_score(y_tr[fm], oof_uni[fm]):.8f} | ROC={roc_auc_score(y_tr[fm], oof_uni[fm]):.10f}", flush=True)

        X_ft_tr, X_ft_te = get_X(full_rep, cand_tr, False), get_X(full_rep, cand_te, True)
        te_uni_ft = np.zeros(n_te, dtype=np.float64)
        for sd in [5211, 5212]:
            bf = lgb.train({**uni_params, 'random_state': sd}, lgb.Dataset(X_ft_tr, label=y_tr[cand_tr]), num_boost_round=max(int(np.mean(iters_u) * 1.12), 200))
            te_uni_ft[cand_te] += bf.predict(X_ft_te) / 2.0
        te_uni = 0.50 * te_uni_cv + 0.50 * te_uni_ft
        evaluate_predictions(train_pd, oof_uni, folds, label="lgb_v5_uni (326 Features)")
        np.save(f"{OUT_DIR}/oof_lgb_v5_uni.npy", oof_uni)
        np.save(f"{OUT_DIR}/test_lgb_v5_uni.npy", te_uni)

    # 3. xgb_v5_spec
    if os.path.exists(f"{OUT_DIR}/oof_xgb_v5_spec.npy") and os.path.exists(f"{OUT_DIR}/test_xgb_v5_spec.npy"):
        print("\nSkipping xgb_v5_spec (already saved)", flush=True)
    else:
        print("\n--- Training xgb_v5_spec (326 Features, Hist CPU) ---", flush=True)
        xgb_p = {
            'objective': 'binary:logistic', 'eval_metric': 'logloss', 'tree_method': 'hist',
            'nthread': 8, 'learning_rate': 0.03, 'max_depth': 7, 'min_child_weight': 4.0,
            'subsample': 0.85, 'colsample_bytree': 0.72, 'colsample_bylevel': 0.80,
            'reg_alpha': 0.8, 'reg_lambda': 3.5, 'max_bin': 512, 'seed': 5300,
        }
        oof_xgb = np.zeros(n_tr, dtype=np.float64)
        te_xgb_cv = np.zeros(n_te, dtype=np.float64)
        te_xgb_ft = np.zeros(n_te, dtype=np.float64)
        spec_cfgs = {
            'PAYMENT':  {'max_depth': 6, 'min_child_weight': 3.0, 'colsample_bytree': 0.75},
            'TRANSFER': {'max_depth': 7, 'min_child_weight': 4.0, 'colsample_bytree': 0.70},
            'CASH_OUT': {'max_depth': 7, 'min_child_weight': 4.0, 'colsample_bytree': 0.70},
        }
        for t_name, cfg in spec_cfgs.items():
            t_tr_m = (train_pd['type'].values == t_name)
            t_te_m = (test_pd['type'].values == t_name)
            p = {**xgb_p, **cfg}
            b_iters = []
            for f in range(N_FOLDS):
                tr_m, va_m = (folds != f) & t_tr_m, (folds == f) & t_tr_m
                dtr = xgb.DMatrix(get_X(fold_rep[f], tr_m, False), label=y_tr[tr_m])
                dva = xgb.DMatrix(get_X(fold_rep[f], va_m, False), label=y_tr[va_m])
                dte = xgb.DMatrix(get_X(fold_rep[f], t_te_m, True))
                bst = xgb.train(p, dtr, num_boost_round=2200, evals=[(dva, 'val')], early_stopping_rounds=90, verbose_eval=False)
                b_iters.append(bst.best_iteration + 1)
                oof_xgb[va_m] = bst.predict(dva, iteration_range=(0, bst.best_iteration + 1))
                te_xgb_cv[t_te_m] += bst.predict(dte, iteration_range=(0, bst.best_iteration + 1)) / N_FOLDS

            d_ft_tr = xgb.DMatrix(get_X(full_rep, t_tr_m, False), label=y_tr[t_tr_m])
            d_ft_te = xgb.DMatrix(get_X(full_rep, t_te_m, True))
            for sd in [5311, 5312]:
                bf = xgb.train({**p, 'seed': sd}, d_ft_tr, num_boost_round=max(int(np.mean(b_iters) * 1.12), 200))
                te_xgb_ft[t_te_m] += bf.predict(d_ft_te) / 2.0
            print(f"  XGB v5 Spec {t_name:8s}: PR={average_precision_score(y_tr[t_tr_m], oof_xgb[t_tr_m]):.8f} | ROC={roc_auc_score(y_tr[t_tr_m], oof_xgb[t_tr_m]):.10f}", flush=True)

        te_xgb = 0.50 * te_xgb_cv + 0.50 * te_xgb_ft
        evaluate_predictions(train_pd, oof_xgb, folds, label="xgb_v5_spec (326 Features)")
        np.save(f"{OUT_DIR}/oof_xgb_v5_spec.npy", oof_xgb)
        np.save(f"{OUT_DIR}/test_xgb_v5_spec.npy", te_xgb)
    print(f"Finished CPU v5 Stage-1 models in {time.time() - t0:.1f}s!", flush=True)


def run_gpu_models(train_pd, test_pd, folds, cand_tr, cand_te, y_tr, X_base, oh_type, fold_rep, full_rep):
    t0 = time.time()
    n_tr, n_te = len(train_pd), len(test_pd)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def get_X(rep_mat, mask_bool, is_test=False):
        if not is_test:
            return np.hstack([X_base[:n_tr][mask_bool], rep_mat[:n_tr][mask_bool]])
        else:
            return np.hstack([X_base[n_tr:][mask_bool], rep_mat[n_tr:][mask_bool]])

    # 1. cat_v5_spec
    if os.path.exists(f"{OUT_DIR}/oof_cat_v5_spec.npy") and os.path.exists(f"{OUT_DIR}/test_cat_v5_spec.npy"):
        print("\nSkipping cat_v5_spec (already saved)", flush=True)
    else:
        print("\n--- Training cat_v5_spec (GPU Per-Type Specialists, 326 Features) ---", flush=True)
        oof_cat = np.zeros(n_tr, dtype=np.float64)
        te_cat_cv = np.zeros(n_te, dtype=np.float64)
        te_cat_ft = np.zeros(n_te, dtype=np.float64)
        for t_name, dv in [('PAYMENT', 6), ('TRANSFER', 7), ('CASH_OUT', 7)]:
            t_tr_m = (train_pd['type'].values == t_name)
            t_te_m = (test_pd['type'].values == t_name)
            b_iters = []
            for f in range(N_FOLDS):
                tr_m, va_m = (folds != f) & t_tr_m, (folds == f) & t_tr_m
                X_tr_f, X_va_f, X_te_f = get_X(fold_rep[f], tr_m, False), get_X(fold_rep[f], va_m, False), get_X(fold_rep[f], t_te_m, True)
                cb = CatBoostClassifier(
                    iterations=3500, learning_rate=0.035, depth=dv, l2_leaf_reg=5.5,
                    random_strength=0.8, bagging_temperature=0.5, border_count=254,
                    loss_function='Logloss', eval_metric='Logloss', task_type='GPU',
                    random_seed=5400 + f, verbose=False,
                )
                cb.fit(X_tr_f, y_tr[tr_m], eval_set=(X_va_f, y_tr[va_m]), early_stopping_rounds=150, verbose=False)
                b_iters.append(cb.get_best_iteration())
                oof_cat[va_m] = cb.predict_proba(X_va_f)[:, 1]
                te_cat_cv[t_te_m] += cb.predict_proba(X_te_f)[:, 1] / N_FOLDS

            X_ft_tr, X_ft_te = get_X(full_rep, t_tr_m, False), get_X(full_rep, t_te_m, True)
            f_iter = max(int(np.mean(b_iters) * 1.12), 400)
            for sd in [5411, 5412]:
                cb_f = CatBoostClassifier(
                    iterations=f_iter, learning_rate=0.035, depth=dv, l2_leaf_reg=5.5,
                    random_strength=0.8, bagging_temperature=0.5, border_count=254,
                    loss_function='Logloss', task_type='GPU', random_seed=sd, verbose=False,
                )
                cb_f.fit(X_ft_tr, y_tr[t_tr_m], verbose=False)
                te_cat_ft[t_te_m] += cb_f.predict_proba(X_ft_te)[:, 1] / 2.0
            print(f"  Cat v5 Spec {t_name:8s}: PR={average_precision_score(y_tr[t_tr_m], oof_cat[t_tr_m]):.8f} | ROC={roc_auc_score(y_tr[t_tr_m], oof_cat[t_tr_m]):.10f}", flush=True)

        te_cat = 0.50 * te_cat_cv + 0.50 * te_cat_ft
        evaluate_predictions(train_pd, oof_cat, folds, label="cat_v5_spec (GPU Per-Type 326 Features)")
        np.save(f"{OUT_DIR}/oof_cat_v5_spec.npy", oof_cat)
        np.save(f"{OUT_DIR}/test_cat_v5_spec.npy", te_cat)

    # 2. nn_v5_cal (GPU-Resident DualStreamTabularNetV5)
    if os.path.exists(f"{OUT_DIR}/oof_nn_v5_cal.npy") and os.path.exists(f"{OUT_DIR}/test_nn_v5_cal.npy"):
        print("\nSkipping nn_v5_cal (already saved)", flush=True)
    else:
        print("\n--- Training nn_v5_cal (GPU-Resident DualStreamTabularNetV5, 329 Features) ---", flush=True)
        X_clean = np.nan_to_num(X_base, nan=0.0, posinf=1e5, neginf=-1e5)

        def get_nn_raw(rep_mat, mask_bool, is_test=False):
            if not is_test:
                return np.hstack([X_clean[:n_tr][mask_bool], rep_mat[:n_tr][mask_bool], oh_type[:n_tr][mask_bool]])
            else:
                return np.hstack([X_clean[n_tr:][mask_bool], rep_mat[n_tr:][mask_bool], oh_type[n_tr:][mask_bool]])

        y_f32 = y_tr.astype(np.float32)
        oof_nn = np.zeros(n_tr, dtype=np.float64)
        te_nn_cv = np.zeros(n_te, dtype=np.float64)
        b_eps = []

        for f in range(N_FOLDS):
            ft0 = time.time()
            tr_m, va_m = (folds != f) & cand_tr, (folds == f) & cand_tr
            X_tr_s, scaler = fit_dual_scaler(get_nn_raw(fold_rep[f], tr_m, False), seed=5500 + f)
            X_va_s = apply_dual_scaler(get_nn_raw(fold_rep[f], va_m, False), scaler)
            X_te_s = apply_dual_scaler(get_nn_raw(fold_rep[f], cand_te, True), scaler)

            X_tr_g = torch.from_numpy(X_tr_s).to(device)
            y_tr_g = torch.from_numpy(y_f32[tr_m]).to(device)
            X_va_g = torch.from_numpy(X_va_s).to(device)
            y_va_g = torch.from_numpy(y_f32[va_m]).to(device)
            X_te_g = torch.from_numpy(X_te_s).to(device)

            vp, tp, bep = train_nn_gpu_resident(X_tr_g, y_tr_g, X_va_g, y_va_g, X_te_g, device, epochs=15, seed=5550 + f)
            oof_nn[va_m] = vp
            te_nn_cv[cand_te] += tp / N_FOLDS
            b_eps.append(bep)

            del X_tr_g, y_tr_g, X_va_g, y_va_g, X_te_g
            torch.cuda.empty_cache()
            fm = folds == f
            print(f"  NN v5 Fold {f} ({time.time()-ft0:.1f}s): ep={bep} | PR={average_precision_score(y_tr[fm], oof_nn[fm]):.6f} | ROC={roc_auc_score(y_tr[fm], oof_nn[fm]):.8f}", flush=True)

        X_ft_s, ft_scaler = fit_dual_scaler(get_nn_raw(full_rep, cand_tr, False), seed=5600)
        X_ft_te_s = apply_dual_scaler(get_nn_raw(full_rep, cand_te, True), ft_scaler)
        X_ft_g = torch.from_numpy(X_ft_s).to(device)
        y_ft_g = torch.from_numpy(y_f32[cand_tr]).to(device)
        X_ft_te_g = torch.from_numpy(X_ft_te_s).to(device)
        ep_ft = max(int(np.round(np.mean(b_eps))) + 1, 12)
        te_nn_ft = np.zeros(n_te, dtype=np.float64)
        for sd in [5611, 5612]:
            _, tpc, _ = train_nn_gpu_resident(X_ft_g, y_ft_g, None, None, X_ft_te_g, device, epochs=ep_ft, seed=sd)
            te_nn_ft[cand_te] += tpc / 2.0

        del X_ft_g, y_ft_g, X_ft_te_g
        torch.cuda.empty_cache()

        te_nn = 0.50 * te_nn_cv + 0.50 * te_nn_ft
        evaluate_predictions(train_pd, oof_nn, folds, label="nn_v5_cal (GPU DualStream 326+ Features)")
        np.save(f"{OUT_DIR}/oof_nn_v5_cal.npy", oof_nn)
        np.save(f"{OUT_DIR}/test_nn_v5_cal.npy", te_nn)
    print(f"Finished GPU v5 Stage-1 models in {time.time() - t0:.1f}s!", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['cpu', 'gpu', 'all'], default='all')
    args = parser.parse_args()

    train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    full_origs = np.concatenate([train_pd['nameOrig'].values, test_pd['nameOrig'].values]).astype(np.int64)
    full_dests = np.concatenate([train_pd['nameDest'].values, test_pd['nameDest'].values]).astype(np.int64)
    full_steps = np.concatenate([train_pd['step'].values, test_pd['step'].values]).astype(np.int64)

    X_base = pl.read_parquet(f"{DATA_DIR}/features_v5_champ.parquet").to_numpy().astype(np.float32)
    base_cols = pl.read_parquet(f"{DATA_DIR}/features_v5_champ.parquet", n_rows=1).columns
    links_df = pl.read_parquet(f"{DATA_DIR}/graph_links_v4.parquet").to_pandas()

    type_ids_all = X_base[:, base_cols.index('type_id')].astype(np.int8)
    is_np_all = X_base[:, base_cols.index('is_new_pair_24h')].astype(np.int32)
    oh_type = np.eye(5, dtype=np.float32)[type_ids_all][:, :3]

    folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
    cand_tr = train_pd['type'].isin(CANDIDATE_TYPES).values
    cand_te = test_pd['type'].isin(CANDIDATE_TYPES).values
    y_tr = train_pd['isFraud'].values.astype(np.int32)

    fold_rep = {
        f: compute_nested_reputation_v4(full_origs, full_dests, full_steps, type_ids_all, is_np_all, links_df, y_tr, folds, outer_val_fold=f)
        for f in range(N_FOLDS)
    }
    full_rep = compute_nested_reputation_v4(full_origs, full_dests, full_steps, type_ids_all, is_np_all, links_df, y_tr, folds, outer_val_fold=None)

    if args.mode in ('cpu', 'all'):
        run_cpu_models(train_pd, test_pd, folds, cand_tr, cand_te, y_tr, X_base, fold_rep, full_rep)
    if args.mode in ('gpu', 'all'):
        run_gpu_models(train_pd, test_pd, folds, cand_tr, cand_te, y_tr, X_base, oh_type, fold_rep, full_rep)


if __name__ == '__main__':
    main()
