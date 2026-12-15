import os
import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import QuantileTransformer, SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from validation import assign_time_folds, N_FOLDS
from reputation_v4 import compute_nested_reputation_v4, REP_V4_COLS

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"

SOLO_BASE_COLS = [
    'amount', 'log_amt', 'dist_sim_start', 'dist_sim_end', 'hour', 'is_biz_hour',
    'orig_n_total', 'orig_n_pay', 'orig_n_co', 'orig_n_ci', 'orig_n_deb', 'orig_n_tr',
    'orig_role_share', 'dest_n_total', 'dest_is_ephem_le6', 'dest_is_sink1',
    'amt_to_clean_med', 'amt_to_clean_q90', 'amt_to_clean_max_loo', 'log_amt_z_clean',
    'amt_to_clean_mod_med', 'amt_to_clean_mod_q90', 'amt_to_clean_mod_max_loo', 'log_amt_z_clean_mod',
    'amt_to_orig_type_med', 'amt_to_ot_loo_max', 'amt_to_ot_loo2_max',
    'amt_to_cot_med', 'amt_to_cot_max_loo', 'log_amt_z_cot_loo', 'cot_n_loo', 'clean_n',
    'orig_mod_loyalty_loo', 'orig_type_loyalty_loo',
    'orig_clean_cash_agents', 'orig_clean_cash_tx_loo', 'orig_cash_agent_conc',
    'orig_min_dist_clean_h', 'type_min_dist_clean_h', 'orig_hour_circ_dist', 'clean_hour_R',
    'hour_gap_log_pval', 'type_hour_gap_log_pval', 'clean_h_pm1_frac', 'clean_h0_frac',
    'w3_orig_all', 'w6_orig_all', 'w6_orig_nco', 'w12_orig_nco', 'w24_orig_nco', 'w48_orig_nco',
    'w12_orig_ntr', 'w24_orig_ntr', 'w12_ntr_cv', 'tr_cadence_w1_over_w12', 'w6_orig_m12',
    'w6_np_drain_to_clean_med', 'dt_prev_orig', 'dt_next_orig', 'co_interarrival_min',
    'cust_in_b24', 'cust_in_b72', 'amt_to_cust_in_b24', 'amt_to_cust_in_b72',
    'cust_f24_replenish_ratio', 'h_since_cust_in_cap72',
    'ato_solo_score', 'smooth_ato_logodds_proxy', 'joint_personal_chisq', 'solo_loyal_agent_shock',
]

SOLO_REP_KEEP = [
    'rep_dest_f_tr_cnt', 'rep_dest_f_ntr_rate', 'rep_orig_f_co_cnt', 'rep_orig_f_nco_rate',
    'rep_orig_f_root_tr_cnt', 'rep_dest_agent_f_co_cnt', 'rep_dest_agent_f_co_rate',
    'rep_newpair_dest_mule_risk', 'rep_newpair_orig_mule_risk',
]


class SoloResMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.25):
        super().__init__()
        self.skip = nn.Linear(in_dim, 1)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return (self.net(x) + 0.30 * self.skip(x)).squeeze(-1)


def _scale_mlp_fit(X_tr: np.ndarray, seed: int):
    qt = QuantileTransformer(n_quantiles=min(500, max(50, len(X_tr) // 4)), output_distribution='normal', random_state=seed)
    X_qt = np.clip(qt.fit_transform(X_tr), -5.0, 5.0).astype(np.float32)
    X_sl = np.sign(X_tr) * np.log1p(np.abs(X_tr))
    mu = X_sl.mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(X_sl.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
    X_sn = np.clip((X_sl - mu) / sd, -6.0, 6.0).astype(np.float32)
    return np.hstack([X_qt, X_sn]), (qt, mu, sd)


def _scale_mlp_apply(X_q: np.ndarray, scaler):
    qt, mu, sd = scaler
    X_qt = np.clip(qt.transform(X_q), -5.0, 5.0).astype(np.float32)
    X_sl = np.sign(X_q) * np.log1p(np.abs(X_q))
    X_sn = np.clip((X_sl - mu) / sd, -6.0, 6.0).astype(np.float32)
    return np.hstack([X_qt, X_sn])


def train_solo_mlp(X_tr, y_tr, X_va, y_va, X_te, device, epochs: int, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xs_tr, sc = _scale_mlp_fit(X_tr, seed)
    Xs_te = _scale_mlp_apply(X_te, sc)
    xt_tr = torch.from_numpy(Xs_tr).to(device)
    yt_tr = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    xt_te = torch.from_numpy(Xs_te).to(device)
    if X_va is not None:
        xt_va = torch.from_numpy(_scale_mlp_apply(X_va, sc)).to(device)
        yt_va = torch.from_numpy(y_va.astype(np.float32)).to(device)
    else:
        xt_va, yt_va = None, None

    model = SoloResMLP(Xs_tr.shape[1], hidden=128, dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    crit = nn.BCEWithLogitsLoss()

    n_s = len(Xs_tr)
    bs = 512
    snaps = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_s, device=device)
        for s in range(0, n_s, bs):
            idx = perm[s:s + bs]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xt_tr[idx]), yt_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            if xt_va is not None:
                va_l = model(xt_va)
                vl = crit(va_l, yt_va).item()
                if len(snaps) < 3 or vl < snaps[-1][0]:
                    snaps.append((vl, torch.sigmoid(va_l).cpu().numpy(), torch.sigmoid(model(xt_te)).cpu().numpy(), ep + 1))
                    snaps.sort(key=lambda x: x[0])
                    snaps = snaps[:3]
            else:
                if ep >= epochs - 3:
                    snaps.append((0.0, None, torch.sigmoid(model(xt_te)).cpu().numpy(), ep + 1))

    te_p = np.mean([s[2] for s in snaps], axis=0)
    if xt_va is not None:
        va_p = np.mean([s[1] for s in snaps], axis=0)
        return va_p, te_p, snaps[0][3]
    return None, te_p, epochs


def train_subpop_specialist(
    name: str, sub_tr_m: np.ndarray, sub_te_m: np.ndarray,
    X_solo_tr: np.ndarray, X_solo_te: np.ndarray,
    fold_reps: dict, full_rep: np.ndarray, rep_idx: list[int],
    y_tr: np.ndarray, folds: np.ndarray, device: torch.device
):
    n_tr = len(y_tr)
    n_te = len(sub_te_m)
    print(f"\n=== Training Solo Subpopulation [{name}]: train_rows={sub_tr_m.sum()} (pos={y_tr[sub_tr_m].sum()}), test_rows={sub_te_m.sum()} ===", flush=True)

    def get_M(rep_m, mask_b, is_test=False):
        if not is_test:
            return np.hstack([X_solo_tr[mask_b], rep_m[:n_tr][mask_b][:, rep_idx]])
        else:
            return np.hstack([X_solo_te[mask_b], rep_m[n_tr:][mask_b][:, rep_idx]])

    oof_4 = np.zeros((n_tr, 4), dtype=np.float64)
    te_cv_4 = np.zeros((n_te, 4), dtype=np.float64)
    te_ft_4 = np.zeros((n_te, 4), dtype=np.float64)
    it_lgb, it_cat, ep_mlp = [], [], []

    lgb_p = {
        'objective': 'binary', 'metric': 'binary_logloss', 'learning_rate': 0.02,
        'num_leaves': 15, 'max_depth': 4, 'min_child_samples': 15,
        'subsample': 0.80, 'subsample_freq': 1, 'colsample_bytree': 0.75,
        'reg_alpha': 1.0, 'reg_lambda': 6.0, 'n_jobs': 6, 'random_state': 42, 'verbose': -1,
    }

    for f in range(N_FOLDS):
        tr_m = sub_tr_m & (folds != f)
        va_m = sub_tr_m & (folds == f)
        Xtr = get_M(fold_reps[f], tr_m, False)
        Xva = get_M(fold_reps[f], va_m, False)
        Xte = get_M(fold_reps[f], sub_te_m, True)
        yt, yv = y_tr[tr_m], y_tr[va_m]

        # 1) Fast Spline-GAM (top-25 smooth features -> 125 splines, ~2s!)
        gam = make_pipeline(
            QuantileTransformer(n_quantiles=500, output_distribution='normal', random_state=700 + f),
            SplineTransformer(n_knots=4, degree=2),
            LogisticRegression(C=0.25, max_iter=250)
        )
        gam.fit(Xtr[:, :35], yt)
        oof_4[va_m, 0] = gam.predict_proba(Xva[:, :35])[:, 1]
        te_cv_4[sub_te_m, 0] += gam.predict_proba(Xte[:, :35])[:, 1] / N_FOLDS

        # 2) Shallow LightGBM
        dtr = lgb.Dataset(Xtr, label=yt)
        dva = lgb.Dataset(Xva, label=yv, reference=dtr)
        bst = lgb.train(lgb_p, dtr, num_boost_round=1200, valid_sets=[dva], callbacks=[lgb.early_stopping(70, verbose=False)])
        it_lgb.append(bst.best_iteration)
        oof_4[va_m, 1] = bst.predict(Xva, num_iteration=bst.best_iteration)
        te_cv_4[sub_te_m, 1] += bst.predict(Xte, num_iteration=bst.best_iteration) / N_FOLDS

        # 3) Shallow GPU CatBoost
        cb = CatBoostClassifier(
            iterations=1800, learning_rate=0.025, depth=5, l2_leaf_reg=8.0,
            loss_function='Logloss', eval_metric='Logloss', task_type='GPU', random_seed=800 + f, verbose=False
        )
        cb.fit(Xtr, yt, eval_set=(Xva, yv), early_stopping_rounds=100, verbose=False)
        it_cat.append(cb.get_best_iteration())
        oof_4[va_m, 2] = cb.predict_proba(Xva)[:, 1]
        te_cv_4[sub_te_m, 2] += cb.predict_proba(Xte)[:, 1] / N_FOLDS

        # 4) GPU Smooth Residual MLP
        vp, tp, bep = train_solo_mlp(Xtr, yt, Xva, yv, Xte, device, epochs=24, seed=900 + f)
        oof_4[va_m, 3] = vp
        te_cv_4[sub_te_m, 3] += tp / N_FOLDS
        ep_mlp.append(bep)

    # 100%-Train 2-Seed Retraining (`50/50` test blend)
    Xft_tr = get_M(full_rep, sub_tr_m, False)
    Xft_te = get_M(full_rep, sub_te_m, True)
    yft = y_tr[sub_tr_m]
    for sd in [951, 952]:
        gam_f = make_pipeline(
            QuantileTransformer(n_quantiles=500, output_distribution='normal', random_state=sd),
            SplineTransformer(n_knots=4, degree=2),
            LogisticRegression(C=0.25, max_iter=250)
        )
        gam_f.fit(Xft_tr[:, :35], yft)
        te_ft_4[sub_te_m, 0] += gam_f.predict_proba(Xft_te[:, :35])[:, 1] / 2.0

        bf = lgb.train({**lgb_p, 'random_state': sd}, lgb.Dataset(Xft_tr, label=yft), num_boost_round=max(int(np.mean(it_lgb) * 1.12), 100))
        te_ft_4[sub_te_m, 1] += bf.predict(Xft_te) / 2.0

        cbf = CatBoostClassifier(
            iterations=max(int(np.mean(it_cat) * 1.12), 150), learning_rate=0.025, depth=5, l2_leaf_reg=8.0,
            loss_function='Logloss', task_type='GPU', random_seed=sd, verbose=False
        )
        cbf.fit(Xft_tr, yft, verbose=False)
        te_ft_4[sub_te_m, 2] += cbf.predict_proba(Xft_te)[:, 1] / 2.0

        _, tpm, _ = train_solo_mlp(Xft_tr, yft, None, None, Xft_te, device, epochs=max(int(np.round(np.mean(ep_mlp))) + 1, 16), seed=sd)
        te_ft_4[sub_te_m, 3] += tpm / 2.0

    te_4 = 0.50 * te_cv_4 + 0.50 * te_ft_4
    for i, nm in enumerate(['SplineGAM', 'ShallowLGB', 'CatDepth5', 'ResMLP']):
        print(f"  [{name}] {nm:10s}: Sub-ROC={roc_auc_score(y_tr[sub_tr_m], oof_4[sub_tr_m, i]):.6f} | Sub-PR={average_precision_score(y_tr[sub_tr_m], oof_4[sub_tr_m, i]):.6f}", flush=True)

    # Strictly OOF L2-shrunk log-loss blend (50% prob + 50% logit mix) across the 4 solo models
    oof_ens = np.zeros(n_tr, dtype=np.float64)
    te_ens = np.zeros(n_te, dtype=np.float64)
    LO = logit(np.clip(oof_4, 1e-7, 1.0 - 1e-7))
    LT = logit(np.clip(te_4, 1e-7, 1.0 - 1e-7))

    for f in range(N_FOLDS):
        tr_c = sub_tr_m & (folds != f)
        va_c = sub_tr_m & (folds == f)
        Om, LOm, yt = oof_4[tr_c], LO[tr_c], y_tr[tr_c]

        def obj(w_raw):
            w = np.maximum(w_raw, 0.0)
            s = np.sum(w)
            if s <= 1e-12:
                return 1e9
            w /= s
            p = np.clip(0.55 * (Om @ w) + 0.45 * expit(LOm @ w), 1e-7, 1.0 - 1e-7)
            return 10000.0 * log_loss(yt, p) + 0.5 * np.sum((w - 0.25) ** 2)

        res = minimize(obj, np.full(4, 0.25), method='L-BFGS-B', bounds=[(0.0, 1.0)] * 4, options={'ftol': 1e-12})
        w = np.maximum(res.x, 0.0)
        w /= np.sum(w)
        oof_ens[va_c] = 0.55 * (oof_4[va_c] @ w) + 0.45 * expit(LO[va_c] @ w)
        te_ens[sub_te_m] += (0.55 * (te_4[sub_te_m] @ w) + 0.45 * expit(LT[sub_te_m] @ w)) / N_FOLDS
        if f == N_FOLDS - 1:
            print(f"  [{name}] Solo Ens Weights: GAM={w[0]:.3f}, LGB={w[1]:.3f}, Cat={w[2]:.3f}, MLP={w[3]:.3f} | Ens Sub-ROC={roc_auc_score(y_tr[sub_tr_m], oof_ens[sub_tr_m]):.6f}", flush=True)

    return oof_ens, te_ens


def main():
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tr = pd.read_csv(f"{DATA_DIR}/train.csv")
    te = pd.read_csv(f"{DATA_DIR}/test.csv")
    n_tr, n_te = len(tr), len(te)

    X5 = pl.read_parquet(f"{DATA_DIR}/features_v5_champ.parquet").to_pandas()
    links4 = pl.read_parquet(f"{DATA_DIR}/graph_links_v4.parquet").to_pandas()

    full_o = np.concatenate([tr['nameOrig'].values, te['nameOrig'].values]).astype(np.int64)
    full_d = np.concatenate([tr['nameDest'].values, te['nameDest'].values]).astype(np.int64)
    full_s = np.concatenate([tr['step'].values, te['step'].values]).astype(np.int64)
    t_ids = X5['type_id'].values.astype(np.int8)
    is_np = X5['is_new_pair_24h'].values.astype(np.int32)
    folds = assign_time_folds(tr['step'].values, N_FOLDS)
    y_tr = tr['isFraud'].values

    fold_reps = {
        f: compute_nested_reputation_v4(full_o, full_d, full_s, t_ids, is_np, links4, y_tr, folds, outer_val_fold=f)
        for f in range(N_FOLDS)
    }
    full_rep = compute_nested_reputation_v4(full_o, full_d, full_s, t_ids, is_np, links4, y_tr, folds, outer_val_fold=None)
    rep_idx = [REP_V4_COLS.index(c) for c in SOLO_REP_KEEP]

    X_solo_all = np.nan_to_num(X5[SOLO_BASE_COLS].to_numpy().astype(np.float32), nan=0.0, posinf=1e5, neginf=-1e5)
    X_solo_tr, X_solo_te = X_solo_all[:n_tr], X_solo_all[n_tr:]

    Xtr_df, Xte_df = X5.iloc[:n_tr], X5.iloc[n_tr:]
    m_solo_co_tr = (tr['type'].values == 'CASH_OUT') & (Xtr_df['is_new_pair_24h'].values == 1) & (Xtr_df['hung_bwd_ratio'].values < 0) & (Xtr_df['w12_orig_ntr'].values == 0)
    m_solo_co_te = (te['type'].values == 'CASH_OUT') & (Xte_df['is_new_pair_24h'].values == 1) & (Xte_df['hung_bwd_ratio'].values < 0) & (Xte_df['w12_orig_ntr'].values == 0)

    m_solo_tr_tr = (tr['type'].values == 'TRANSFER') & (Xtr_df['is_new_pair_24h'].values == 1) & (Xtr_df['hung_fwd_ratio'].values < 0) & (Xtr_df['hung_bwd_ratio'].values < 0)
    m_solo_tr_te = (te['type'].values == 'TRANSFER') & (Xte_df['is_new_pair_24h'].values == 1) & (Xte_df['hung_fwd_ratio'].values < 0) & (Xte_df['hung_bwd_ratio'].values < 0)

    oof_co, te_co = train_subpop_specialist("Solo-CASH_OUT", m_solo_co_tr, m_solo_co_te, X_solo_tr, X_solo_te, fold_reps, full_rep, rep_idx, y_tr, folds, device)
    oof_tr, te_tr = train_subpop_specialist("Unlinked-TRANSFER", m_solo_tr_tr, m_solo_tr_te, X_solo_tr, X_solo_te, fold_reps, full_rep, rep_idx, y_tr, folds, device)

    oof_solo = np.zeros(n_tr, dtype=np.float64)
    te_solo = np.zeros(n_te, dtype=np.float64)
    oof_solo[m_solo_co_tr] = oof_co[m_solo_co_tr]
    oof_solo[m_solo_tr_tr] = oof_tr[m_solo_tr_tr]
    te_solo[m_solo_co_te] = te_co[m_solo_co_te]
    te_solo[m_solo_tr_te] = te_tr[m_solo_tr_te]

    np.save(f"{OUT_DIR}/oof_v5_solo_spec.npy", oof_solo)
    np.save(f"{OUT_DIR}/test_v5_solo_spec.npy", te_solo)

    # Direct verification against v4 Champion!
    o4 = np.load(f"{OUT_DIR}/oof_v4_champion.npy")
    m_any = m_solo_co_tr | m_solo_tr_tr
    print(f"\n=== SOLO-ATO IMPACT ON TOP WORST CASE 299796 & 15011 ===")
    print(f"  idx=299796: v4={o4[299796]:.6f} -> solo_spec={oof_solo[299796]:.6f}")
    print(f"  idx=15011 : v4={o4[15011]:.6f} -> solo_spec={oof_solo[15011]:.6f}")

    ob = o4.copy()
    ob[m_any] = 0.75 * o4[m_any] + 0.25 * oof_solo[m_any]
    print(f"  Global OOF v4           : PR={average_precision_score(y_tr, o4):.8f} | ROC={roc_auc_score(y_tr, o4):.10f}")
    print(f"  Global OOF + 25% SoloSpc: PR={average_precision_score(y_tr, ob):.8f} | ROC={roc_auc_score(y_tr, ob):.10f}")
    print(f"Completed v5 Solo-ATO Specialists in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
