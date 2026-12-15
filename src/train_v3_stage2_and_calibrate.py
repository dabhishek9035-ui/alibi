import os
import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import logit, expit
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from validation import assign_time_folds, evaluate_predictions, CANDIDATE_TYPES, N_FOLDS
from reputation_v3 import compute_nested_reputation_for_fold, REP_COLS
from make_submission import create_and_verify_submission

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"
SUB_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\submissions"
ROOT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib"


def safe_logit(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    return logit(np.clip(p, eps, 1.0 - eps)).astype(np.float32)


def unweight_spw(p: np.ndarray, spw: float) -> np.ndarray:
    return expit(logit(np.clip(p, 1e-7, 1.0 - 1e-7)) - np.log(spw))


def _window_sum_and_loo_max(keys: np.ndarray, accts: np.ndarray, steps: np.ndarray,
                            vals: np.ndarray, w_left: int, w_right: int):
    low_keys = accts * 10000 + (steps - w_left)
    high_keys = accts * 10000 + (steps + w_right)
    L = np.searchsorted(keys, low_keys, side='left')
    R = np.searchsorted(keys, high_keys, side='right')

    cs = np.empty(len(vals) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(vals, out=cs[1:])

    cnt_other = np.maximum((R - L) - 1, 0).astype(np.float32)
    sum_other = np.maximum((cs[R] - cs[L]) - vals, 0.0).astype(np.float32)
    mean_other = np.where(cnt_other > 0, sum_other / np.maximum(cnt_other, 1.0), 0.0).astype(np.float32)

    max_other = np.zeros(len(vals), dtype=np.float32)
    multi = np.flatnonzero((R - L) > 1)
    for idx in multi:
        seg = vals[L[idx]:R[idx]]
        rel = idx - L[idx]
        if rel == 0:
            max_other[idx] = seg[1:].max()
        elif rel == len(seg) - 1:
            max_other[idx] = seg[:-1].max()
        else:
            max_other[idx] = max(seg[:rel].max(), seg[rel+1:].max())

    return cnt_other, sum_other, mean_other, max_other


def build_s2_v3_base_features(df_full: pd.DataFrame, X_v3_base: pd.DataFrame, links: pd.DataFrame,
                              p_dict_all: dict[str, np.ndarray], p1_cal: np.ndarray, p1_spw: np.ndarray) -> pd.DataFrame:
    n = len(df_full)
    m_names = sorted(p_dict_all.keys())
    P_mat = np.column_stack([p_dict_all[m] for m in m_names])
    L_mat = safe_logit(P_mat)

    p_std = P_mat.std(axis=1).astype(np.float32)
    p_max = P_mat.max(axis=1).astype(np.float32)
    p_min = P_mat.min(axis=1).astype(np.float32)
    l_std = L_mat.std(axis=1).astype(np.float32)
    l_max = L_mat.max(axis=1).astype(np.float32)

    next_tx = links['next_tx'].values
    prev_tx = links['prev_tx'].values
    link_fwd = links['link_fwd'].values
    link_bwd = links['link_bwd'].values

    m1_up_p1 = np.where(prev_tx >= 0, p1_cal[np.maximum(prev_tx, 0)], -1.0).astype(np.float32)
    m1_dn_p1 = np.where(next_tx >= 0, p1_cal[np.maximum(next_tx, 0)], -1.0).astype(np.float32)
    best_up_p1 = np.where(link_bwd >= 0, p1_cal[np.maximum(link_bwd, 0)], -1.0).astype(np.float32)
    best_dn_p1 = np.where(link_fwd >= 0, p1_cal[np.maximum(link_fwd, 0)], -1.0).astype(np.float32)

    # Also propagate tail-sensitive SPW belief across pass-through links!
    best_up_spw = np.where(link_bwd >= 0, p1_spw[np.maximum(link_bwd, 0)], -1.0).astype(np.float32)
    best_dn_spw = np.where(link_fwd >= 0, p1_spw[np.maximum(link_fwd, 0)], -1.0).astype(np.float32)

    m1_up_logit = np.where(prev_tx >= 0, safe_logit(np.maximum(m1_up_p1, 0.0)), -16.0).astype(np.float32)
    m1_dn_logit = np.where(next_tx >= 0, safe_logit(np.maximum(m1_dn_p1, 0.0)), -16.0).astype(np.float32)

    chain_max_p1 = p1_cal.astype(np.float32).copy()
    chain_root_p1 = p1_cal.astype(np.float32).copy()
    chain_sink_p1 = p1_cal.astype(np.float32).copy()
    chain_max_spw = p1_spw.astype(np.float32).copy()

    cur_f = next_tx.copy()
    for _ in range(5):
        v = cur_f >= 0
        if not np.any(v):
            break
        vt = cur_f[v]
        chain_max_p1[v] = np.maximum(chain_max_p1[v], p1_cal[vt].astype(np.float32))
        chain_max_spw[v] = np.maximum(chain_max_spw[v], p1_spw[vt].astype(np.float32))
        chain_sink_p1[v] = p1_cal[vt].astype(np.float32)
        cur_f[v] = next_tx[vt]

    cur_b = prev_tx.copy()
    for _ in range(5):
        v = cur_b >= 0
        if not np.any(v):
            break
        vs = cur_b[v]
        chain_max_p1[v] = np.maximum(chain_max_p1[v], p1_cal[vs].astype(np.float32))
        chain_max_spw[v] = np.maximum(chain_max_spw[v], p1_spw[vs].astype(np.float32))
        chain_root_p1[v] = p1_cal[vs].astype(np.float32)
        cur_b[v] = prev_tx[vs]

    steps = df_full['step'].values.astype(np.int64)
    origs = df_full['nameOrig'].values.astype(np.int64)
    dests = df_full['nameDest'].values.astype(np.int64)

    order_o = np.lexsort((steps, origs))
    inv_o = np.empty(n, dtype=np.int32)
    inv_o[order_o] = np.arange(n, dtype=np.int32)
    o_accts, o_steps = origs[order_o], steps[order_o]
    o_keys = o_accts * 10000 + o_steps
    p1_o = p1_cal[order_o]
    spw_o = p1_spw[order_o]
    h80_o = (p1_o > 0.80).astype(np.float64)

    _, o_w1_sum, _, o_w1_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, p1_o, 1, 1)
    _, o_w3_sum, o_w3_mean, o_w3_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, p1_o, 3, 3)
    _, o_w6_sum, o_w6_mean, o_w6_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, p1_o, 6, 6)
    _, o_w12_sum, o_w12_mean, o_w12_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, p1_o, 12, 12)
    _, o_w24_sum, _, o_w24_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, p1_o, 24, 24)
    _, _, _, o_w6_spw_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, spw_o, 6, 6)
    _, o_all30d_h80, _, _ = _window_sum_and_loo_max(o_keys, o_accts, o_steps, h80_o, 999, 999)
    _, o_w24_h80, _, _ = _window_sum_and_loo_max(o_keys, o_accts, o_steps, h80_o, 24, 24)
    orig_other_ep_h80 = np.maximum(o_all30d_h80 - o_w24_h80, 0.0)[inv_o]

    order_d = np.lexsort((steps, dests))
    inv_d = np.empty(n, dtype=np.int32)
    inv_d[order_d] = np.arange(n, dtype=np.int32)
    d_accts, d_steps = dests[order_d], steps[order_d]
    d_keys = d_accts * 10000 + d_steps
    p1_d = p1_cal[order_d]
    h80_d = (p1_d > 0.80).astype(np.float64)

    _, d_w6_sum, _, d_w6_max = _window_sum_and_loo_max(d_keys, d_accts, d_steps, p1_d, 6, 6)
    _, d_w24_sum, _, d_w24_max = _window_sum_and_loo_max(d_keys, d_accts, d_steps, p1_d, 24, 24)
    _, d_all30d_h80, _, _ = _window_sum_and_loo_max(d_keys, d_accts, d_steps, h80_d, 999, 999)
    _, d_w24_h80, _, _ = _window_sum_and_loo_max(d_keys, d_accts, d_steps, h80_d, 24, 24)
    dest_other_ep_h80 = np.maximum(d_all30d_h80 - d_w24_h80, 0.0)[inv_d]

    df_h = pd.DataFrame({'orig': origs, 'dest': dests, 'h80': (p1_cal > 0.80).astype(np.int32)})
    orig_as_dest_h80 = pd.Series(origs).map(df_h.groupby('dest')['h80'].sum()).fillna(0).values.astype(np.float32)
    dest_as_orig_h80 = pd.Series(dests).map(df_h.groupby('orig')['h80'].sum()).fillna(0).values.astype(np.float32)

    s2 = {}
    for i, m in enumerate(m_names):
        s2[f'p1_{m}'] = P_mat[:, i].astype(np.float32)
        s2[f'l1_{m}'] = L_mat[:, i].astype(np.float32)

    s2.update({
        'p1_cal': p1_cal.astype(np.float32),
        'l1_cal': safe_logit(p1_cal),
        'p1_spw': p1_spw.astype(np.float32),
        'l1_spw': safe_logit(p1_spw),
        'p1_std': p_std,
        'p1_range': (p_max - p_min).astype(np.float32),
        'p1_max': p_max,
        'p1_min': p_min,
        'l1_std': l_std,
        'l1_max': l_max,

        'm1_up_p1': m1_up_p1,
        'm1_dn_p1': m1_dn_p1,
        'best_up_p1': best_up_p1,
        'best_dn_p1': best_dn_p1,
        'best_up_spw': best_up_spw,
        'best_dn_spw': best_dn_spw,
        'm1_up_logit': m1_up_logit,
        'm1_dn_logit': m1_dn_logit,
        'chain_max_p1': chain_max_p1,
        'chain_root_p1': chain_root_p1,
        'chain_sink_p1': chain_sink_p1,
        'chain_max_spw': chain_max_spw,
        'joint_pt_up_prod': np.where(m1_up_p1 >= 0, p1_cal * m1_up_p1, -1.0).astype(np.float32),
        'joint_pt_dn_prod': np.where(m1_dn_p1 >= 0, p1_cal * m1_dn_p1, -1.0).astype(np.float32),

        'o_w1_p1_sum': o_w1_sum[inv_o],
        'o_w1_p1_max': o_w1_max[inv_o],
        'o_w3_p1_sum': o_w3_sum[inv_o],
        'o_w3_p1_mean': o_w3_mean[inv_o],
        'o_w3_p1_max': o_w3_max[inv_o],
        'o_w6_p1_sum': o_w6_sum[inv_o],
        'o_w6_p1_mean': o_w6_mean[inv_o],
        'o_w6_p1_max': o_w6_max[inv_o],
        'o_w6_spw_max': o_w6_spw_max[inv_o],
        'o_w12_p1_sum': o_w12_sum[inv_o],
        'o_w12_p1_mean': o_w12_mean[inv_o],
        'o_w12_p1_max': o_w12_max[inv_o],
        'o_w24_p1_sum': o_w24_sum[inv_o],
        'o_w24_p1_max': o_w24_max[inv_o],

        'd_w6_p1_sum': d_w6_sum[inv_d],
        'd_w6_p1_max': d_w6_max[inv_d],
        'd_w24_p1_sum': d_w24_sum[inv_d],
        'd_w24_p1_max': d_w24_max[inv_d],

        'orig_other_ep_h80': orig_other_ep_h80,
        'dest_other_ep_h80': dest_other_ep_h80,
        'orig_as_dest_h80': orig_as_dest_h80,
        'dest_as_orig_h80': dest_as_orig_h80,
    })

    ctx_cols = [
        'type_id', 'modality', 'amount', 'log_amt', 'is_micro_12', 'is_deadzone_12_55',
        'dist_sim_start', 'dist_sim_end',
        'orig_n_total', 'dest_n_total', 'orig_is_ephem_le6', 'dest_is_ephem_le6', 'dest_is_sink1',
        'pair_undir_cnt', 'pair_undir_span', 'is_new_pair_24h', 'dt_nearest_pair',
        'orig_type_loyalty_loo', 'orig_mod_loyalty_loo', 'loyalty_broken_strict',
        'amt_to_clean_med', 'amt_to_clean_mod_med', 'amt_to_clean_mod_max_loo',
        'amt_to_ot_loo_max', 'amt_to_cot_med', 'amt_to_cot_max_loo',
        'orig_hour_circ_dist', 'orig_min_dist_clean_h', 'type_min_dist_clean_h',
        'hour_gap_log_pval', 'type_hour_gap_log_pval', 'clean_h_pm1_frac',
        'dest_w24_pt_cnt', 'orig_w24_pt_cnt', 'ato_solo_score',
        'w0_orig_pay', 'w3_orig_m12', 'w6_orig_m12', 'pay_w4_min_amt', 'pay_w4_max_min_ratio',
        'w12_orig_ntr', 'tr_cadence_w1_over_w12', 'w12_ntr_cv', 'w6_np_drain_to_clean_med',
        'm1_fwd_ratio', 'm1_fwd_dt', 'm1_fwd_bn', 'm1_bwd_ratio', 'm1_bwd_dt', 'm1_bwd_bn',
        'orig_split_flow_ratio_w12', 'dest_split_flow_ratio_w12',
        'orig_pure_mule_cnt', 'dest_pure_mule_cnt', 'chain_total_hops',
        'up_amt_cm_med', 'up_w12_ntr', 'up_min_hdist', 'dn_is_new_pair', 'dn_loy_broken',
    ]
    for c in ctx_cols:
        s2[c] = X_v3_base[c].values.astype(np.float32)

    return pd.DataFrame(s2)


def main():
    t0 = time.time()
    train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    n_tr = len(train_pd)
    n_te = len(test_pd)
    full_pd = pd.concat([
        train_pd[['step', 'type', 'amount', 'nameOrig', 'nameDest']],
        test_pd[['step', 'type', 'amount', 'nameOrig', 'nameDest']]
    ], ignore_index=True)

    X_v3_base = pl.read_parquet(f"{DATA_DIR}/features_v3_base.parquet").to_pandas()
    links = pl.read_parquet(f"{DATA_DIR}/graph_links_v2.parquet").to_pandas()

    folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
    cand_tr = train_pd['type'].isin(CANDIDATE_TYPES).values
    cand_te = test_pd['type'].isin(CANDIDATE_TYPES).values
    y_tr = train_pd['isFraud'].values

    # Load ALL 13 Stage-1 models (v2 + v3 across 4 architectures & 2 loss regimes)!
    s1_names = [
        'lgb_v3_uni', 'lgb_v3_spec', 'lgb_v3_spw',
        'cat_v3_uni', 'cat_v3_spec', 'cat_v3_spw',
        'lgb_v2_uni', 'lgb_v2_spec',
        'xgb_v2_uni', 'xgb_v2_spec',
        'cat_v2_uni', 'cat_v2_spec',
        'nn_v2',
    ]
    oof_s1, test_s1, p_dict_all = {}, {}, {}
    print("=== ALL STAGE-1 MODELS (v2 + v3) ===", flush=True)
    for m in s1_names:
        o = np.load(f"{OUT_DIR}/oof_{m}.npy")
        t = np.load(f"{OUT_DIR}/test_{m}.npy")
        o[~cand_tr] = 0.0
        t[~cand_te] = 0.0
        oof_s1[m] = o
        test_s1[m] = t
        p_dict_all[m] = np.concatenate([o, t])
        f4 = folds == 4
        print(f"  {m:14s}: OOF PR={average_precision_score(y_tr, o):.8f} | ROC={roc_auc_score(y_tr, o):.10f} || F4 PR={average_precision_score(y_tr[f4], o[f4]):.8f} | F4 ROC={roc_auc_score(y_tr[f4], o[f4]):.10f}", flush=True)

    # Fit Type-Conditional L-BFGS-B Stage-1 Consensus (`p1_cal`) AND Tail-Recall Consensus (`p1_spw`)
    cal_keys = ['lgb_v3_uni', 'lgb_v3_spec', 'cat_v3_uni', 'cat_v3_spec', 'lgb_v2_spec', 'cat_v2_spec', 'xgb_v2_spec', 'xgb_v2_uni', 'nn_v2']
    O_cal = np.column_stack([oof_s1[k] for k in cal_keys])
    T_cal = np.column_stack([test_s1[k] for k in cal_keys])
    LO_cal = safe_logit(O_cal)
    LT_cal = safe_logit(T_cal)

    oof_p1_cal = np.zeros(n_tr, dtype=np.float64)
    te_p1_cal = np.zeros(n_te, dtype=np.float64)

    for t_name in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
        t_tr_m = (train_pd['type'].values == t_name)
        t_te_m = (test_pd['type'].values == t_name)
        for f in range(N_FOLDS):
            tr_c = (folds != f) & t_tr_m
            va_c = (folds == f) & t_tr_m
            yt = y_tr[tr_c]
            Om, LOm = O_cal[tr_c], LO_cal[tr_c]
            def obj(v):
                w = np.maximum(v[:-1], 0.0)
                s = np.sum(w)
                if s <= 1e-12:
                    return 1e9
                w = w / s
                a = np.clip(v[-1], 0.0, 1.0)
                p = a * (Om @ w) + (1.0 - a) * expit(LOm @ w)
                return 10000.0 * log_loss(yt, np.clip(p, 1e-7, 1.0 - 1e-7))
            w0 = np.append(np.ones(len(cal_keys)) / len(cal_keys), 0.5)
            res = minimize(obj, w0, method='L-BFGS-B', bounds=[(0.0, 1.0)] * len(w0), options={'ftol': 1e-11, 'maxiter': 250})
            w = np.maximum(res.x[:-1], 0.0)
            w /= np.sum(w)
            a = np.clip(res.x[-1], 0.0, 1.0)
            oof_p1_cal[va_c] = a * (O_cal[va_c] @ w) + (1.0 - a) * expit(LO_cal[va_c] @ w)
            te_p1_cal[t_te_m] += (a * (T_cal[t_te_m] @ w) + (1.0 - a) * expit(LT_cal[t_te_m] @ w)) / N_FOLDS

    oof_p1_spw = 0.50 * oof_s1['lgb_v3_spw'] + 0.50 * oof_s1['cat_v3_spw']
    te_p1_spw = 0.50 * test_s1['lgb_v3_spw'] + 0.50 * test_s1['cat_v3_spw']

    evaluate_predictions(train_pd, oof_p1_cal, folds, label="v3 Stage-1 Calibrated Multi-Family Consensus")
    p1_cal_all = np.concatenate([oof_p1_cal, te_p1_cal])
    p1_spw_all = np.concatenate([oof_p1_spw, te_p1_spw])

    # Build Stage-2 Graph Belief Base Matrix + Nested Fold Reputation!
    print("\nBuilding v3 Stage-2 Graph Belief Matrix...", flush=True)
    S2_base = build_s2_v3_base_features(full_pd, X_v3_base, links, p_dict_all, p1_cal_all, p1_spw_all).to_numpy().astype(np.float32)

    full_origs = full_pd['nameOrig'].values.astype(np.int64)
    full_dests = full_pd['nameDest'].values.astype(np.int64)
    type_ids_all = X_v3_base['type_id'].values.astype(np.int8)
    is_np_all = X_v3_base['is_new_pair_24h'].values.astype(np.int32)

    fold_rep = {
        f: compute_nested_reputation_for_fold(full_origs, full_dests, type_ids_all, is_np_all, y_tr, folds, links, outer_val_fold=f)
        for f in range(N_FOLDS)
    }
    full_rep = compute_nested_reputation_for_fold(full_origs, full_dests, type_ids_all, is_np_all, y_tr, folds, links, outer_val_fold=None)

    def get_S2(rep_m, mask_b, is_test=False):
        if not is_test:
            return np.hstack([S2_base[:n_tr][mask_b], rep_m[:n_tr][mask_b]])
        else:
            return np.hstack([S2_base[n_tr:][mask_b], rep_m[n_tr:][mask_b]])

    # Train 4 Diverse Stage-2 Meta-Models (2 Calibrated + 2 Tail-Recall SPW, each with 5-Fold + 100%-Full-Train Retraining!)
    oof_s2_lgb, te_s2_lgb_cv, te_s2_lgb_ft = np.zeros(n_tr), np.zeros(n_te), np.zeros(n_te)
    oof_s2_lgb_spw, te_s2_lgb_spw_cv, te_s2_lgb_spw_ft = np.zeros(n_tr), np.zeros(n_te), np.zeros(n_te)
    oof_s2_cat, te_s2_cat_cv, te_s2_cat_ft = np.zeros(n_tr), np.zeros(n_te), np.zeros(n_te)
    oof_s2_cat_spw, te_s2_cat_spw_cv, te_s2_cat_spw_ft = np.zeros(n_tr), np.zeros(n_te), np.zeros(n_te)

    it_l1, it_l2, it_c1, it_c2 = [], [], [], []
    p_s2_lgb = {
        'objective': 'binary', 'metric': 'binary_logloss', 'learning_rate': 0.02,
        'num_leaves': 31, 'max_depth': 6, 'min_child_samples': 35,
        'subsample': 0.85, 'subsample_freq': 1, 'colsample_bytree': 0.75,
        'reg_alpha': 1.5, 'reg_lambda': 5.0, 'n_jobs': -1, 'random_state': 3001, 'verbose': -1,
    }
    p_s2_lgb_spw = {**p_s2_lgb, 'scale_pos_weight': 10.0, 'min_child_samples': 20, 'random_state': 3002}

    for f in range(N_FOLDS):
        tr_m = (folds != f) & cand_tr
        va_m = (folds == f) & cand_tr
        X_tr_f = get_S2(fold_rep[f], tr_m, False)
        X_va_f = get_S2(fold_rep[f], va_m, False)
        X_te_f = get_S2(fold_rep[f], cand_te, True)

        # 1) s2_lgb_cal
        dtr = lgb.Dataset(X_tr_f, label=y_tr[tr_m])
        dva = lgb.Dataset(X_va_f, label=y_tr[va_m], reference=dtr)
        b1 = lgb.train(p_s2_lgb, dtr, num_boost_round=1500, valid_sets=[dva], callbacks=[lgb.early_stopping(80, verbose=False)])
        it_l1.append(b1.best_iteration)
        oof_s2_lgb[va_m] = b1.predict(X_va_f, num_iteration=b1.best_iteration)
        te_s2_lgb_cv[cand_te] += b1.predict(X_te_f, num_iteration=b1.best_iteration) / N_FOLDS

        # 2) s2_lgb_spw
        dtr2 = lgb.Dataset(X_tr_f, label=y_tr[tr_m])
        dva2 = lgb.Dataset(X_va_f, label=y_tr[va_m], reference=dtr2)
        b2 = lgb.train(p_s2_lgb_spw, dtr2, num_boost_round=1500, valid_sets=[dva2], callbacks=[lgb.early_stopping(80, verbose=False)])
        it_l2.append(b2.best_iteration)
        oof_s2_lgb_spw[va_m] = unweight_spw(b2.predict(X_va_f, num_iteration=b2.best_iteration), 10.0)
        te_s2_lgb_spw_cv[cand_te] += unweight_spw(b2.predict(X_te_f, num_iteration=b2.best_iteration), 10.0) / N_FOLDS

        # 3) s2_cat_cal
        c1 = CatBoostClassifier(iterations=2000, learning_rate=0.03, depth=6, l2_leaf_reg=8.0,
                                loss_function='Logloss', eval_metric='Logloss', task_type='GPU', random_seed=4000+f, verbose=False)
        c1.fit(X_tr_f, y_tr[tr_m], eval_set=(X_va_f, y_tr[va_m]), early_stopping_rounds=100, verbose=False)
        it_c1.append(c1.get_best_iteration())
        oof_s2_cat[va_m] = c1.predict_proba(X_va_f)[:, 1]
        te_s2_cat_cv[cand_te] += c1.predict_proba(X_te_f)[:, 1] / N_FOLDS

        # 4) s2_cat_spw
        c2 = CatBoostClassifier(iterations=2000, learning_rate=0.03, depth=7, l2_leaf_reg=10.0, scale_pos_weight=10.0,
                                loss_function='Logloss', eval_metric='Logloss', task_type='GPU', random_seed=5000+f, verbose=False)
        c2.fit(X_tr_f, y_tr[tr_m], eval_set=(X_va_f, y_tr[va_m]), early_stopping_rounds=100, verbose=False)
        it_c2.append(c2.get_best_iteration())
        oof_s2_cat_spw[va_m] = unweight_spw(c2.predict_proba(X_va_f)[:, 1], 10.0)
        te_s2_cat_spw_cv[cand_te] += unweight_spw(c2.predict_proba(X_te_f)[:, 1], 10.0) / N_FOLDS

    # Full-train 2-seed retraining for all 4 Stage-2 Meta-Models!
    X_ft_tr = get_S2(full_rep, cand_tr, False)
    X_ft_te = get_S2(full_rep, cand_te, True)
    for sd in [701, 702]:
        bf1 = lgb.train({**p_s2_lgb, 'random_state': sd}, lgb.Dataset(X_ft_tr, label=y_tr[cand_tr]), num_boost_round=max(int(np.mean(it_l1)*1.12), 200))
        te_s2_lgb_ft[cand_te] += bf1.predict(X_ft_te) / 2.0

        bf2 = lgb.train({**p_s2_lgb_spw, 'random_state': sd+10}, lgb.Dataset(X_ft_tr, label=y_tr[cand_tr]), num_boost_round=max(int(np.mean(it_l2)*1.12), 200))
        te_s2_lgb_spw_ft[cand_te] += unweight_spw(bf2.predict(X_ft_te), 10.0) / 2.0

        cf1 = CatBoostClassifier(iterations=max(int(np.mean(it_c1)*1.12), 300), learning_rate=0.03, depth=6, l2_leaf_reg=8.0,
                                 loss_function='Logloss', task_type='GPU', random_seed=sd+20, verbose=False)
        cf1.fit(X_ft_tr, y_tr[cand_tr], verbose=False)
        te_s2_cat_ft[cand_te] += cf1.predict_proba(X_ft_te)[:, 1] / 2.0

        cf2 = CatBoostClassifier(iterations=max(int(np.mean(it_c2)*1.12), 300), learning_rate=0.03, depth=7, l2_leaf_reg=10.0, scale_pos_weight=10.0,
                                 loss_function='Logloss', task_type='GPU', random_seed=sd+30, verbose=False)
        cf2.fit(X_ft_tr, y_tr[cand_tr], verbose=False)
        te_s2_cat_spw_ft[cand_te] += unweight_spw(cf2.predict_proba(X_ft_te)[:, 1], 10.0) / 2.0

    te_s2_lgb = 0.5 * te_s2_lgb_cv + 0.5 * te_s2_lgb_ft
    te_s2_lgb_spw = 0.5 * te_s2_lgb_spw_cv + 0.5 * te_s2_lgb_spw_ft
    te_s2_cat = 0.5 * te_s2_cat_cv + 0.5 * te_s2_cat_ft
    te_s2_cat_spw = 0.5 * te_s2_cat_spw_cv + 0.5 * te_s2_cat_spw_ft

    for lbl_s, vec_s in [
        ("v3 Stage-2 LightGBM Calibrated", oof_s2_lgb),
        ("v3 Stage-2 LightGBM Tail-SPW", oof_s2_lgb_spw),
        ("v3 Stage-2 CatBoost Calibrated", oof_s2_cat),
        ("v3 Stage-2 CatBoost Tail-SPW", oof_s2_cat_spw),
    ]:
        print(f"  {lbl_s:32s}: OOF PR-AUC={average_precision_score(y_tr, vec_s):.8f} | ROC-AUC={roc_auc_score(y_tr, vec_s):.10f}", flush=True)

    # Combine with v2 Champion (`oof_champion.npy` / `test_champion_pure.npy`) for multi-generation stability!
    oof_v2_champ = np.load(f"{OUT_DIR}/oof_champion.npy")
    te_v2_champ = np.load(f"{OUT_DIR}/test_champion_pure.npy")

    meta_oof = np.column_stack([oof_v2_champ, oof_p1_cal, oof_p1_spw, oof_s2_lgb, oof_s2_lgb_spw, oof_s2_cat, oof_s2_cat_spw])
    meta_te = np.column_stack([te_v2_champ, te_p1_cal, te_p1_spw, te_s2_lgb, te_s2_lgb_spw, te_s2_cat, te_s2_cat_spw])
    meta_lo = safe_logit(meta_oof)
    meta_lt = safe_logit(meta_te)

    # Out-of-Fold Optimization directly targeting Hybrid (ROC-AUC + PR-AUC + LogLoss) + Cross-Type Alignment!
    oof_v3_final = np.zeros(n_tr, dtype=np.float64)
    te_v3_final = np.zeros(n_te, dtype=np.float64)

    # Step A: Optimize within-type Probability + Logit hybrid weights via L-BFGS-B + Nelder-Mead on ROC-AUC + PR-AUC
    for t_name in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
        t_tr_m = (train_pd['type'].values == t_name)
        t_te_m = (test_pd['type'].values == t_name)
        for f in range(N_FOLDS):
            tr_c = (folds != f) & t_tr_m
            va_c = (folds == f) & t_tr_m
            yt = y_tr[tr_c]
            Om, LOm = meta_oof[tr_c], meta_lo[tr_c]

            def loss_lbfgs(v):
                w = np.maximum(v[:-1], 0.0)
                s = np.sum(w)
                if s <= 1e-12:
                    return 1e9
                w /= s
                a = np.clip(v[-1], 0.0, 1.0)
                p = a * (Om @ w) + (1.0 - a) * expit(LOm @ w)
                return 10000.0 * log_loss(yt, np.clip(p, 1e-7, 1.0 - 1e-7))

            # Notice: higher `alpha` (probability-space weight!) protects tail positives like 299796 on ROC-AUC!
            init_v = np.array([0.20, 0.15, 0.10, 0.20, 0.10, 0.15, 0.10, 0.65])
            res1 = minimize(loss_lbfgs, init_v, method='L-BFGS-B', bounds=[(0.0, 1.0)] * len(init_v), options={'ftol': 1e-12, 'maxiter': 300})

            # Refine via Powell directly maximizing (ROC-AUC + 0.15 * PR-AUC) on `tr_c`!
            def neg_rank_obj(v):
                w = np.maximum(v[:-1], 0.0)
                s = np.sum(w)
                if s <= 1e-12:
                    return 0.0
                w /= s
                a = np.clip(v[-1], 0.0, 1.0)
                p = a * (Om @ w) + (1.0 - a) * expit(LOm @ w)
                return -(10000.0 * roc_auc_score(yt, p) + 1500.0 * average_precision_score(yt, p) - 10.0 * log_loss(yt, np.clip(p, 1e-7, 1-1e-7)))

            res2 = minimize(neg_rank_obj, res1.x, method='Powell', bounds=[(0.0, 1.0)] * len(init_v), options={'maxiter': 250, 'ftol': 1e-7})
            best_v = res2.x if res2.fun < neg_rank_obj(res1.x) else res1.x
            w = np.maximum(best_v[:-1], 0.0)
            w /= np.sum(w)
            a = np.clip(best_v[-1], 0.0, 1.0)

            oof_v3_final[va_c] = a * (meta_oof[va_c] @ w) + (1.0 - a) * expit(meta_lo[va_c] @ w)
            te_v3_final[t_te_m] += (a * (meta_te[t_te_m] @ w) + (1.0 - a) * expit(meta_lt[t_te_m] @ w)) / N_FOLDS
            if f == N_FOLDS - 1:
                print(f"  v3 Final Weights [{t_name:8s}] (prob_alpha={a:.3f}): {[round(float(x), 3) for x in w]}", flush=True)

    # Step B: Out-of-Fold Cross-Type Affine Logit Temperature & Shift Alignment `(t_scale * logit(p) + t_shift)`!
    # Aligns relative tail thresholds across PAYMENT, TRANSFER, and CASH_OUT directly for Global ROC-AUC + PR-AUC!
    oof_v3_cal = oof_v3_final.copy()
    te_v3_cal = np.zeros(n_te, dtype=np.float64)
    t_arr_tr = train_pd['type'].values
    t_arr_te = test_pd['type'].values

    for f in range(N_FOLDS):
        tr_c = (folds != f) & cand_tr
        va_c = (folds == f) & cand_tr
        yt = y_tr[tr_c]
        l_tr = safe_logit(oof_v3_final[tr_c])
        tp_tr = t_arr_tr[tr_c]
        m_pay = (tp_tr == 'PAYMENT')
        m_trf = (tp_tr == 'TRANSFER')
        m_co = (tp_tr == 'CASH_OUT')

        def cal_obj(params):
            # Reference PAYMENT = (1.0, 0.0); optimize (s_tr, b_tr, s_co, b_co)
            s_tr, b_tr, s_co, b_co = params
            l_adj = l_tr.copy()
            l_adj[m_trf] = s_tr * l_tr[m_trf] + b_tr
            l_adj[m_co] = s_co * l_tr[m_co] + b_co
            p_adj = expit(l_adj)
            return -(10000.0 * roc_auc_score(yt, p_adj) + 1500.0 * average_precision_score(yt, p_adj))

        res_c = minimize(cal_obj, np.array([1.0, 0.0, 1.0, 0.0]), method='Powell',
                         bounds=[(0.7, 1.4), (-1.5, 1.5), (0.7, 1.4), (-1.5, 1.5)], options={'maxiter': 200, 'ftol': 1e-7})
        s_tr, b_tr, s_co, b_co = res_c.x

        # Apply to va_c
        l_va = safe_logit(oof_v3_final[va_c])
        tp_va = t_arr_tr[va_c]
        l_va[tp_va == 'TRANSFER'] = s_tr * l_va[tp_va == 'TRANSFER'] + b_tr
        l_va[tp_va == 'CASH_OUT'] = s_co * l_va[tp_va == 'CASH_OUT'] + b_co
        oof_v3_cal[va_c] = expit(l_va)

        # Apply to cand_te
        l_te = safe_logit(te_v3_final[cand_te])
        tp_te = t_arr_te[cand_te]
        l_te[tp_te == 'TRANSFER'] = s_tr * l_te[tp_te == 'TRANSFER'] + b_tr
        l_te[tp_te == 'CASH_OUT'] = s_co * l_te[tp_te == 'CASH_OUT'] + b_co
        te_v3_cal[cand_te] += expit(l_te) / N_FOLDS

        if f == N_FOLDS - 1:
            print(f"  Cross-Type Alignment: TRANSFER=({s_tr:.3f}, {b_tr:+.3f}), CASH_OUT=({s_co:.3f}, {b_co:+.3f})", flush=True)

    print("\n=== COMPARE BEFORE vs AFTER CROSS-TYPE ALIGNMENT & vs V2 CHAMPION ===", flush=True)
    print(f"  v2 Champion         : OOF PR-AUC={average_precision_score(y_tr, oof_v2_champ):.8f} | OOF ROC-AUC={roc_auc_score(y_tr, oof_v2_champ):.10f}")
    print(f"  v3 Pre-Alignment    : OOF PR-AUC={average_precision_score(y_tr, oof_v3_final):.8f} | OOF ROC-AUC={roc_auc_score(y_tr, oof_v3_final):.10f}")
    print(f"  v3 Post-Alignment   : OOF PR-AUC={average_precision_score(y_tr, oof_v3_cal):.8f} | OOF ROC-AUC={roc_auc_score(y_tr, oof_v3_cal):.10f}")

    # Pick strictly superior CV vector between oof_v3_final and oof_v3_cal!
    score_pre = 10.0 * roc_auc_score(y_tr, oof_v3_final) + average_precision_score(y_tr, oof_v3_final)
    score_post = 10.0 * roc_auc_score(y_tr, oof_v3_cal) + average_precision_score(y_tr, oof_v3_cal)
    if score_post > score_pre:
        best_oof = oof_v3_cal
        best_te_pure = te_v3_cal
        print("  -> Selected Cross-Type Aligned v3 Grand Ensemble!", flush=True)
    else:
        best_oof = oof_v3_final
        best_te_pure = te_v3_final
        print("  -> Selected Pre-Aligned v3 Grand Ensemble!", flush=True)

    evaluate_predictions(train_pd, best_oof, folds, label="V3 WORLD-#1 GRAND ENSEMBLE")
    print("\n=== PER-FOLD ROC-AUC (v2 Champion -> v3 Grand Ensemble) ===", flush=True)
    for f in range(N_FOLDS):
        fm = folds == f
        r_old = roc_auc_score(y_tr[fm], oof_v2_champ[fm])
        r_new = roc_auc_score(y_tr[fm], best_oof[fm])
        p_new = average_precision_score(y_tr[fm], best_oof[fm])
        print(f"  Fold {f}: PR-AUC={p_new:.8f} | ROC-AUC: {r_old:.10f} -> {r_new:.10f} (err ratio={(1-r_new)/max(1-r_old,1e-12):.3f}x)", flush=True)

    # Apply Smooth Right-Horizon Censoring Protection to Private LB tail (step > 695)!
    tail_preds = np.load(f"{OUT_DIR}/test_tail_censored_lgb.npy")
    rem_hours = (719.0 - test_pd['step'].values).astype(np.float64)
    w_cens = 0.50 * np.clip((24.0 - rem_hours) / 24.0, 0.0, 1.0)
    tc_te = test_pd['type'].isin(['TRANSFER', 'CASH_OUT']).values & (w_cens > 0)

    best_te_horizon = best_te_pure.copy()
    best_te_horizon[tc_te] = (1.0 - w_cens[tc_te]) * best_te_pure[tc_te] + w_cens[tc_te] * tail_preds[tc_te]

    np.save(f"{OUT_DIR}/oof_v3_champion.npy", best_oof)
    np.save(f"{OUT_DIR}/test_v3_champion_horizon.npy", best_te_horizon)
    np.save(f"{OUT_DIR}/test_v3_champion_pure.npy", best_te_pure)

    create_and_verify_submission(f"{OUT_DIR}/test_v3_champion_horizon.npy", f"{ROOT_DIR}/submission_v3.csv")
    create_and_verify_submission(f"{OUT_DIR}/test_v3_champion_horizon.npy", f"{ROOT_DIR}/submission.csv")
    create_and_verify_submission(f"{OUT_DIR}/test_v3_champion_pure.npy", f"{SUB_DIR}/submission_v3_pure.csv")
    print(f"Completed v3 Stage-2 & Calibration in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
