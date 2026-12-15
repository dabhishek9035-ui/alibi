import os
import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
import torch
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import QuantileTransformer, SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from validation import assign_time_folds, N_FOLDS
from reputation_v7 import compute_nested_reputation_v7, REP_V7_COLS
from train_v5_solo_specialists import SOLO_BASE_COLS, SOLO_REP_KEEP, train_solo_mlp

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"

SOLO_V7_ADDONS = [
    'orig_clean_tx_cnt', 'orig_clean_channel_share',
    'orig_structural_mule_purity', 'orig_loeo_mule_purity',
    'orig_clean_ot_q75_loo', 'amt_to_cot_q75_loo',
    'solo_off_hour_med_shock', 'solo_wallet_drain_shock',
    'is_fraud_only_repeat_agent', 'is_eff_new_pair',
    'loo_w24_ntr_cnt', 'loo_w24_ntr_cv',
    'amt_to_loo_w24_ntr_mean', 'abs_log_dev_loo_w24_ntr',
]

SOLO_V7_COLS = SOLO_BASE_COLS + SOLO_V7_ADDONS
SOLO_REP_V7_KEEP = SOLO_REP_KEEP + ['rep_dest_f_purity', 'rep_orig_f_purity']


def _spw_recal(p_raw: np.ndarray, spw: float = 3.0) -> np.ndarray:
    l_raw = logit(np.clip(p_raw, 1e-7, 1.0 - 1e-7))
    return expit(l_raw - np.log(spw))


def train_subpop_specialist_v7(
    name: str, sub_tr_m: np.ndarray, sub_te_m: np.ndarray,
    X_solo_tr: np.ndarray, X_solo_te: np.ndarray,
    fold_reps: dict, full_rep: np.ndarray, rep_idx: list[int],
    y_tr: np.ndarray, folds: np.ndarray, device: torch.device
):
    n_tr = len(y_tr)
    n_te = len(sub_te_m)
    print(f"\n=== Training v7 Solo Subpopulation [{name}]: train_rows={sub_tr_m.sum()} (pos={y_tr[sub_tr_m].sum()}), test_rows={sub_te_m.sum()} ===", flush=True)

    def get_M(rep_m, mask_b, is_test=False):
        if not is_test:
            return np.hstack([X_solo_tr[mask_b], rep_m[:n_tr][mask_b][:, rep_idx]])
        else:
            return np.hstack([X_solo_te[mask_b], rep_m[n_tr:][mask_b][:, rep_idx]])

    oof_5 = np.zeros((n_tr, 5), dtype=np.float64)
    te_folds_5 = np.zeros((N_FOLDS, n_te, 5), dtype=np.float64)
    te_cv_5 = np.zeros((n_te, 5), dtype=np.float64)
    te_ft_5 = np.zeros((n_te, 5), dtype=np.float64)
    it_lgb, it_spw, it_cat, ep_mlp = [], [], [], []

    lgb_cal_p = {
        'objective': 'binary', 'metric': 'binary_logloss', 'learning_rate': 0.02,
        'num_leaves': 15, 'max_depth': 4, 'min_child_samples': 15,
        'subsample': 0.80, 'subsample_freq': 1, 'colsample_bytree': 0.75,
        'reg_alpha': 1.2, 'reg_lambda': 7.0, 'n_jobs': 6, 'verbose': -1,
    }
    SPW = 3.0
    lgb_spw_p = {**lgb_cal_p, 'scale_pos_weight': SPW, 'reg_lambda': 8.0}

    for f in range(N_FOLDS):
        tr_m = sub_tr_m & (folds != f)
        va_m = sub_tr_m & (folds == f)
        Xtr = get_M(fold_reps[f], tr_m, False)
        Xva = get_M(fold_reps[f], va_m, False)
        Xte = get_M(fold_reps[f], sub_te_m, True)
        yt, yv = y_tr[tr_m], y_tr[va_m]

        # 1) Full-Feature Spline-GAM
        gam = make_pipeline(
            QuantileTransformer(n_quantiles=500, output_distribution='normal', random_state=700 + f),
            SplineTransformer(n_knots=3, degree=2),
            LogisticRegression(C=0.20, max_iter=300)
        )
        gam.fit(Xtr, yt)
        oof_5[va_m, 0] = gam.predict_proba(Xva)[:, 1]
        p_gam_te = gam.predict_proba(Xte)[:, 1]
        te_folds_5[f, sub_te_m, 0] = p_gam_te
        te_cv_5[sub_te_m, 0] += p_gam_te / N_FOLDS

        # 2) Calibrated Shallow LightGBM (2 seeds averaged per fold)
        va_l_acc, te_l_acc = np.zeros(len(Xva)), np.zeros(len(Xte))
        for sd_off in [42, 142]:
            dtr = lgb.Dataset(Xtr, label=yt)
            dva = lgb.Dataset(Xva, label=yv, reference=dtr)
            bst = lgb.train({**lgb_cal_p, 'random_state': sd_off + f}, dtr, num_boost_round=1200,
                            valid_sets=[dva], callbacks=[lgb.early_stopping(70, verbose=False)])
            it_lgb.append(bst.best_iteration)
            va_l_acc += bst.predict(Xva, num_iteration=bst.best_iteration) / 2.0
            te_l_acc += bst.predict(Xte, num_iteration=bst.best_iteration) / 2.0
        oof_5[va_m, 1] = va_l_acc
        te_folds_5[f, sub_te_m, 1] = te_l_acc
        te_cv_5[sub_te_m, 1] += te_l_acc / N_FOLDS

        # 3) Prior-Recalibrated SPW Shallow LightGBM
        dtr_s = lgb.Dataset(Xtr, label=yt)
        dva_s = lgb.Dataset(Xva, label=yv, reference=dtr_s)
        bst_s = lgb.train({**lgb_spw_p, 'random_state': 242 + f}, dtr_s, num_boost_round=1200,
                          valid_sets=[dva_s], callbacks=[lgb.early_stopping(70, verbose=False)])
        it_spw.append(bst_s.best_iteration)
        oof_5[va_m, 2] = _spw_recal(bst_s.predict(Xva, num_iteration=bst_s.best_iteration), SPW)
        p_spw_te = _spw_recal(bst_s.predict(Xte, num_iteration=bst_s.best_iteration), SPW)
        te_folds_5[f, sub_te_m, 2] = p_spw_te
        te_cv_5[sub_te_m, 2] += p_spw_te / N_FOLDS

        # 4) Shallow GPU CatBoost
        cb = CatBoostClassifier(
            iterations=1800, learning_rate=0.025, depth=5, l2_leaf_reg=8.0,
            loss_function='Logloss', eval_metric='Logloss', task_type='GPU', random_seed=800 + f, verbose=False
        )
        cb.fit(Xtr, yt, eval_set=(Xva, yv), early_stopping_rounds=100, verbose=False)
        it_cat.append(cb.get_best_iteration())
        oof_5[va_m, 3] = cb.predict_proba(Xva)[:, 1]
        p_cat_te = cb.predict_proba(Xte)[:, 1]
        te_folds_5[f, sub_te_m, 3] = p_cat_te
        te_cv_5[sub_te_m, 3] += p_cat_te / N_FOLDS

        # 5) GPU Smooth Residual MLP
        vp, tp, bep = train_solo_mlp(Xtr, yt, Xva, yv, Xte, device, epochs=24, seed=900 + f)
        oof_5[va_m, 4] = vp
        te_folds_5[f, sub_te_m, 4] = tp
        te_cv_5[sub_te_m, 4] += tp / N_FOLDS
        ep_mlp.append(bep)

    # 100%-Train 2-Seed Retraining (50/50 test blend)
    Xft_tr = get_M(full_rep, sub_tr_m, False)
    Xft_te = get_M(full_rep, sub_te_m, True)
    yft = y_tr[sub_tr_m]
    for sd in [971, 972]:
        gam_f = make_pipeline(
            QuantileTransformer(n_quantiles=500, output_distribution='normal', random_state=sd),
            SplineTransformer(n_knots=3, degree=2),
            LogisticRegression(C=0.20, max_iter=300)
        )
        gam_f.fit(Xft_tr, yft)
        te_ft_5[sub_te_m, 0] += gam_f.predict_proba(Xft_te)[:, 1] / 2.0

        bf = lgb.train({**lgb_cal_p, 'random_state': sd}, lgb.Dataset(Xft_tr, label=yft),
                       num_boost_round=max(int(np.mean(it_lgb) * 1.12), 100))
        te_ft_5[sub_te_m, 1] += bf.predict(Xft_te) / 2.0

        bfs = lgb.train({**lgb_spw_p, 'random_state': sd + 10}, lgb.Dataset(Xft_tr, label=yft),
                        num_boost_round=max(int(np.mean(it_spw) * 1.12), 100))
        te_ft_5[sub_te_m, 2] += _spw_recal(bfs.predict(Xft_te), SPW) / 2.0

        cbf = CatBoostClassifier(
            iterations=max(int(np.mean(it_cat) * 1.12), 150), learning_rate=0.025, depth=5, l2_leaf_reg=8.0,
            loss_function='Logloss', task_type='GPU', random_seed=sd, verbose=False
        )
        cbf.fit(Xft_tr, yft, verbose=False)
        te_ft_5[sub_te_m, 3] += cbf.predict_proba(Xft_te)[:, 1] / 2.0

        _, tpm, _ = train_solo_mlp(Xft_tr, yft, None, None, Xft_te, device,
                                   epochs=max(int(np.round(np.mean(ep_mlp))) + 1, 16), seed=sd)
        te_ft_5[sub_te_m, 4] += tpm / 2.0

    te_5 = 0.50 * te_cv_5 + 0.50 * te_ft_5
    for i, nm in enumerate(['SplineGAM', 'ShallowLGB', 'SPW_LGB', 'CatDepth5', 'ResMLP']):
        print(f"  [{name}] {nm:10s}: Sub-ROC={roc_auc_score(y_tr[sub_tr_m], oof_5[sub_tr_m, i]):.6f} | Sub-PR={average_precision_score(y_tr[sub_tr_m], oof_5[sub_tr_m, i]):.6f}", flush=True)

    # Strictly OOF L2-shrunk log-loss blend
    oof_ens = np.zeros(n_tr, dtype=np.float64)
    te_ens = np.zeros(n_te, dtype=np.float64)
    te_ens_folds = np.zeros((N_FOLDS, n_te), dtype=np.float64)
    LO = logit(np.clip(oof_5, 1e-7, 1.0 - 1e-7))
    LT = logit(np.clip(te_5, 1e-7, 1.0 - 1e-7))

    for f in range(N_FOLDS):
        tr_c = sub_tr_m & (folds != f)
        va_c = sub_tr_m & (folds == f)
        Om, LOm, yt = oof_5[tr_c], LO[tr_c], y_tr[tr_c]

        def ll_obj(w_raw):
            w = np.maximum(w_raw, 0.0)
            s = np.sum(w)
            if s <= 1e-12:
                return 1e9
            w /= s
            p = np.clip(0.55 * (Om @ w) + 0.45 * expit(LOm @ w), 1e-7, 1.0 - 1e-7)
            return 10000.0 * log_loss(yt, p) + 0.8 * np.sum((w - 0.20) ** 2)

        res0 = minimize(ll_obj, np.full(5, 0.20), method='L-BFGS-B', bounds=[(0.0, 1.0)] * 5, options={'ftol': 1e-12})
        w = np.maximum(res0.x, 0.0)
        w /= np.sum(w)

        oof_ens[va_c] = 0.55 * (oof_5[va_c] @ w) + 0.45 * expit(LO[va_c] @ w)
        te_ens[sub_te_m] += (0.55 * (te_5[sub_te_m] @ w) + 0.45 * expit(LT[sub_te_m] @ w)) / N_FOLDS

        # Per-fold isolated test prediction using fold-f's 5 CV models (blind to Fold f labels!)
        Tf = te_folds_5[f, sub_te_m]
        LTf = logit(np.clip(Tf, 1e-7, 1.0 - 1e-7))
        te_ens_folds[f, sub_te_m] = 0.55 * (Tf @ w) + 0.45 * expit(LTf @ w)

        if f == N_FOLDS - 1:
            print(
                f"  [{name}] Solo Ens Weights: GAM={w[0]:.3f}, LGB={w[1]:.3f}, SPW={w[2]:.3f}, Cat={w[3]:.3f}, MLP={w[4]:.3f} | "
                f"Ens Sub-ROC={roc_auc_score(y_tr[sub_tr_m], oof_ens[sub_tr_m]):.6f}, Sub-PR={average_precision_score(y_tr[sub_tr_m], oof_ens[sub_tr_m]):.6f}",
                flush=True
            )

    return oof_ens, te_ens, te_ens_folds


def main():
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tr = pd.read_csv(f"{DATA_DIR}/train.csv")
    te = pd.read_csv(f"{DATA_DIR}/test.csv")
    n_tr, n_te = len(tr), len(te)

    X7 = pl.read_parquet(f"{DATA_DIR}/features_v7.parquet").to_pandas()
    L7 = pl.read_parquet(f"{DATA_DIR}/graph_links_v7.parquet").to_pandas()

    full_o = np.concatenate([tr['nameOrig'].values, te['nameOrig'].values]).astype(np.int64)
    full_d = np.concatenate([tr['nameDest'].values, te['nameDest'].values]).astype(np.int64)
    full_s = np.concatenate([tr['step'].values, te['step'].values]).astype(np.int64)
    t_ids = X7['type_id'].values.astype(np.int8)
    enp = X7['is_eff_new_pair'].values.astype(np.int32)
    clean_pair = (X7['orig_clean_tx_cnt'].values, X7['dest_clean_tx_cnt'].values)
    folds = assign_time_folds(tr['step'].values, N_FOLDS)
    y_tr = tr['isFraud'].values

    fold_reps = {
        f: compute_nested_reputation_v7(full_o, full_d, full_s, t_ids, enp, clean_pair, L7, y_tr, folds, outer_val_fold=f)
        for f in range(N_FOLDS)
    }
    full_rep = compute_nested_reputation_v7(full_o, full_d, full_s, t_ids, enp, clean_pair, L7, y_tr, folds, outer_val_fold=None)
    rep_idx = [REP_V7_COLS.index(c) for c in SOLO_REP_V7_KEEP]

    X_solo_all = np.nan_to_num(X7[SOLO_V7_COLS].to_numpy().astype(np.float32), nan=0.0, posinf=1e5, neginf=-1e5)
    X_solo_tr, X_solo_te = X_solo_all[:n_tr], X_solo_all[n_tr:]

    Xtr_df, Xte_df = X7.iloc[:n_tr], X7.iloc[n_tr:]
    m_sco_tr = (
        (tr['type'].values == 'CASH_OUT') & (Xtr_df['is_eff_new_pair'].values == 1) &
        (Xtr_df['hung7_bwd_ratio'].values < 0) & (Xtr_df['pt_split_out'].values == 0) &
        (Xtr_df['pt_merge_out'].values == 0) & (Xtr_df['w12_orig_ntr'].values == 0)
    )
    m_sco_te = (
        (te['type'].values == 'CASH_OUT') & (Xte_df['is_eff_new_pair'].values == 1) &
        (Xte_df['hung7_bwd_ratio'].values < 0) & (Xte_df['pt_split_out'].values == 0) &
        (Xte_df['pt_merge_out'].values == 0) & (Xte_df['w12_orig_ntr'].values == 0)
    )
    m_str_tr = (
        (tr['type'].values == 'TRANSFER') & (Xtr_df['is_eff_new_pair'].values == 1) &
        (Xtr_df['hung7_fwd_ratio'].values < 0) & (Xtr_df['hung7_bwd_ratio'].values < 0) &
        (Xtr_df['pt_split_in'].values == 0)
    )
    m_str_te = (
        (te['type'].values == 'TRANSFER') & (Xte_df['is_eff_new_pair'].values == 1) &
        (Xte_df['hung7_fwd_ratio'].values < 0) & (Xte_df['hung7_bwd_ratio'].values < 0) &
        (Xte_df['pt_split_in'].values == 0)
    )

    oof_co, te_co, te_co_f = train_subpop_specialist_v7("Solo-CASH_OUT", m_sco_tr, m_sco_te, X_solo_tr, X_solo_te, fold_reps, full_rep, rep_idx, y_tr, folds, device)
    oof_tr, te_tr, te_tr_f = train_subpop_specialist_v7("Solo-TRANSFER", m_str_tr, m_str_te, X_solo_tr, X_solo_te, fold_reps, full_rep, rep_idx, y_tr, folds, device)

    oof_v7_solo = oof_co + oof_tr
    te_v7_solo = te_co + te_tr
    te_folds_v7_solo = te_co_f + te_tr_f

    oof_v5_solo = np.load(f"{OUT_DIR}/oof_v5_solo_spec.npy")
    print(f"\nCompare Solo-CO Sub-ROC: v5={roc_auc_score(y_tr[m_sco_tr], oof_v5_solo[m_sco_tr]):.6f} -> v7={roc_auc_score(y_tr[m_sco_tr], oof_v7_solo[m_sco_tr]):.6f}")
    print(f"Compare Solo-CO Sub-PR : v5={average_precision_score(y_tr[m_sco_tr], oof_v5_solo[m_sco_tr]):.6f} -> v7={average_precision_score(y_tr[m_sco_tr], oof_v7_solo[m_sco_tr]):.6f}")
    print(f"Hard Solo ATOs: rid=755571 v5={oof_v5_solo[755571]:.6f} -> v7={oof_v7_solo[755571]:.6f} | rid=299796 v5={oof_v5_solo[299796]:.6f} -> v7={oof_v7_solo[299796]:.6f} | rid=15011 v5={oof_v5_solo[15011]:.6f} -> v7={oof_v7_solo[15011]:.6f}", flush=True)

    np.save(f"{OUT_DIR}/oof_v7_solo_spec.npy", oof_v7_solo)
    np.save(f"{OUT_DIR}/test_v7_solo_spec.npy", te_v7_solo)
    np.save(f"{OUT_DIR}/test_folds_v7_solo_spec.npy", te_folds_v7_solo)
    print(f"Saved models/oof_v7_solo_spec.npy, test_v7_solo_spec.npy, and test_folds_v7_solo_spec.npy in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
