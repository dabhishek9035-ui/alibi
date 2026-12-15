import os
import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import logit, expit
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from validation import assign_time_folds, evaluate_predictions, CANDIDATE_TYPES, N_FOLDS

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return logit(np.clip(p, eps, 1.0 - eps)).astype(np.float32)


def _window_sum_and_loo_max(keys: np.ndarray, accts: np.ndarray, steps: np.ndarray,
                            vals: np.ndarray, w_left: int, w_right: int):
    """
    Computes exact leave-self-out window sum, count, and max over [step - w_left, step + w_right]
    on arrays pre-sorted by `keys = accts * 10000 + steps`.
    """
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
        # exclude self at position `idx`
        rel = idx - L[idx]
        if rel == 0:
            max_other[idx] = seg[1:].max()
        elif rel == len(seg) - 1:
            max_other[idx] = seg[:-1].max()
        else:
            max_other[idx] = max(seg[:rel].max(), seg[rel+1:].max())

    return cnt_other, sum_other, mean_other, max_other


def build_stage2_features(df_full: pd.DataFrame, X_v2: pd.DataFrame, links: pd.DataFrame,
                          p_dict_all: dict[str, np.ndarray]) -> pd.DataFrame:
    """
    Builds leak-free Stage-2 Graph Belief Propagation & Multi-Family Meta-Features!
    `p_dict_all` maps each Stage-1 model name to its 1.095M vector (OOF on train + pred on test).
    """
    n = len(df_full)
    model_names = sorted(p_dict_all.keys())
    P_mat = np.column_stack([p_dict_all[m] for m in model_names])  # [N, M]
    L_mat = safe_logit(P_mat)

    # Use the Type-Conditional Multi-Family Optimal consensus (`s1_type_opt`) as the primary propagated belief!
    p1 = p_dict_all['s1_type_opt'].astype(np.float64)

    p_std = P_mat.std(axis=1).astype(np.float32)
    p_max = P_mat.max(axis=1).astype(np.float32)
    p_min = P_mat.min(axis=1).astype(np.float32)
    l_std = L_mat.std(axis=1).astype(np.float32)

    # 1. Propagate Stage-1 belief across Pass-Through Graph Edges!
    next_tx = links['next_tx'].values
    prev_tx = links['prev_tx'].values
    link_fwd = links['link_fwd'].values
    link_bwd = links['link_bwd'].values

    m1_up_p1 = np.where(prev_tx >= 0, p1[np.maximum(prev_tx, 0)], -1.0).astype(np.float32)
    m1_dn_p1 = np.where(next_tx >= 0, p1[np.maximum(next_tx, 0)], -1.0).astype(np.float32)
    best_up_p1 = np.where(link_bwd >= 0, p1[np.maximum(link_bwd, 0)], -1.0).astype(np.float32)
    best_dn_p1 = np.where(link_fwd >= 0, p1[np.maximum(link_fwd, 0)], -1.0).astype(np.float32)

    m1_up_logit = np.where(prev_tx >= 0, safe_logit(np.maximum(m1_up_p1, 0.0)), -15.0).astype(np.float32)
    m1_dn_logit = np.where(next_tx >= 0, safe_logit(np.maximum(m1_dn_p1, 0.0)), -15.0).astype(np.float32)

    # Multi-hop chain max / min / root / sink Stage-1 probability
    chain_max_p1 = p1.astype(np.float32).copy()
    chain_root_p1 = p1.astype(np.float32).copy()
    chain_sink_p1 = p1.astype(np.float32).copy()

    cur_f = next_tx.copy()
    for _ in range(5):
        v = cur_f >= 0
        if not np.any(v):
            break
        vt = cur_f[v]
        chain_max_p1[v] = np.maximum(chain_max_p1[v], p1[vt].astype(np.float32))
        chain_sink_p1[v] = p1[vt].astype(np.float32)
        cur_f[v] = next_tx[vt]

    cur_b = prev_tx.copy()
    for _ in range(5):
        v = cur_b >= 0
        if not np.any(v):
            break
        vs = cur_b[v]
        chain_max_p1[v] = np.maximum(chain_max_p1[v], p1[vs].astype(np.float32))
        chain_root_p1[v] = p1[vs].astype(np.float32)
        cur_b[v] = prev_tx[vs]

    # 2. Propagate Leave-Self-Out Episode Stage-1 Belief on `nameOrig` and `nameDest`!
    steps = df_full['step'].values.astype(np.int64)
    origs = df_full['nameOrig'].values.astype(np.int64)
    dests = df_full['nameDest'].values.astype(np.int64)

    order_o = np.lexsort((steps, origs))
    inv_o = np.empty(n, dtype=np.int32)
    inv_o[order_o] = np.arange(n, dtype=np.int32)
    o_accts = origs[order_o]
    o_steps = steps[order_o]
    o_keys = o_accts * 10000 + o_steps
    p1_o = p1[order_o]
    high80_o = (p1_o > 0.80).astype(np.float64)
    high50_o = (p1_o > 0.50).astype(np.float64)

    _, o_w1_sum, o_w1_mean, o_w1_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, p1_o, 1, 1)
    _, o_w3_sum, o_w3_mean, o_w3_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, p1_o, 3, 3)
    _, o_w6_sum, o_w6_mean, o_w6_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, p1_o, 6, 6)
    _, o_w12_sum, o_w12_mean, o_w12_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, p1_o, 12, 12)
    _, o_w24_sum, o_w24_mean, o_w24_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, p1_o, 24, 24)
    _, o_all30d_h80_sum, _, _ = _window_sum_and_loo_max(o_keys, o_accts, o_steps, high80_o, 999, 999)
    _, o_w24_h80_sum, _, _ = _window_sum_and_loo_max(o_keys, o_accts, o_steps, high80_o, 24, 24)
    # Other-episode (>24h away!) high-prob count for nameOrig!
    orig_other_ep_h80 = np.maximum(o_all30d_h80_sum - o_w24_h80_sum, 0.0)[inv_o]

    # Same on nameDest!
    order_d = np.lexsort((steps, dests))
    inv_d = np.empty(n, dtype=np.int32)
    inv_d[order_d] = np.arange(n, dtype=np.int32)
    d_accts = dests[order_d]
    d_steps = steps[order_d]
    d_keys = d_accts * 10000 + d_steps
    p1_d = p1[order_d]
    high80_d = (p1_d > 0.80).astype(np.float64)

    _, d_w6_sum, d_w6_mean, d_w6_max = _window_sum_and_loo_max(d_keys, d_accts, d_steps, p1_d, 6, 6)
    _, d_w24_sum, d_w24_mean, d_w24_max = _window_sum_and_loo_max(d_keys, d_accts, d_steps, p1_d, 24, 24)
    _, d_all30d_h80_sum, _, _ = _window_sum_and_loo_max(d_keys, d_accts, d_steps, high80_d, 999, 999)
    _, d_w24_h80_sum, _, _ = _window_sum_and_loo_max(d_keys, d_accts, d_steps, high80_d, 24, 24)
    dest_other_ep_h80 = np.maximum(d_all30d_h80_sum - d_w24_h80_sum, 0.0)[inv_d]

    # Also cross-role: how many other-episode (>24h away) high-p1 incoming TRANSFERs did `nameOrig` receive as `nameDest`?
    # Build per-account 30d high-p1 counts as orig and as dest!
    df_h = pd.DataFrame({'orig': origs, 'dest': dests, 'h80': (p1 > 0.80).astype(np.int32), 'h50': (p1 > 0.50).astype(np.int32)})
    acct_h80_as_orig = df_h.groupby('orig')['h80'].sum()
    acct_h80_as_dest = df_h.groupby('dest')['h80'].sum()
    orig_as_dest_h80 = pd.Series(origs).map(acct_h80_as_dest).fillna(0).values.astype(np.float32)
    dest_as_orig_h80 = pd.Series(dests).map(acct_h80_as_orig).fillna(0).values.astype(np.float32)

    s2 = {}
    for i, m in enumerate(model_names):
        s2[f'p1_{m}'] = P_mat[:, i].astype(np.float32)
        s2[f'l1_{m}'] = L_mat[:, i].astype(np.float32)

    s2.update({
        'p1_consensus': p1.astype(np.float32),
        'l1_consensus': safe_logit(p1),
        'p1_std': p_std,
        'p1_range': (p_max - p_min).astype(np.float32),
        'p1_max': p_max,
        'p1_min': p_min,
        'l1_std': l_std,

        # Pass-through propagated beliefs
        'm1_up_p1': m1_up_p1,
        'm1_dn_p1': m1_dn_p1,
        'best_up_p1': best_up_p1,
        'best_dn_p1': best_dn_p1,
        'm1_up_logit': m1_up_logit,
        'm1_dn_logit': m1_dn_logit,
        'chain_max_p1': chain_max_p1,
        'chain_root_p1': chain_root_p1,
        'chain_sink_p1': chain_sink_p1,
        'joint_pt_up_prod': np.where(m1_up_p1 >= 0, p1 * m1_up_p1, -1.0).astype(np.float32),
        'joint_pt_dn_prod': np.where(m1_dn_p1 >= 0, p1 * m1_dn_p1, -1.0).astype(np.float32),

        # Episode leave-self-out propagated beliefs
        'o_w1_p1_sum': o_w1_sum[inv_o],
        'o_w1_p1_max': o_w1_max[inv_o],
        'o_w3_p1_sum': o_w3_sum[inv_o],
        'o_w3_p1_mean': o_w3_mean[inv_o],
        'o_w3_p1_max': o_w3_max[inv_o],
        'o_w6_p1_sum': o_w6_sum[inv_o],
        'o_w6_p1_mean': o_w6_mean[inv_o],
        'o_w6_p1_max': o_w6_max[inv_o],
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

    # Include essential structural context features so Stage-2 knows counterparty loyalty, zones, & boundaries!
    ctx_cols = [
        'type_id', 'modality', 'amount', 'log_amt', 'is_micro_12', 'is_deadzone_12_55',
        'dist_sim_start', 'dist_sim_end',
        'orig_n_total', 'dest_n_total', 'orig_is_ephem_le6', 'dest_is_ephem_le6', 'dest_is_sink1',
        'pair_undir_cnt', 'pair_undir_span', 'is_new_pair_24h', 'dt_nearest_pair',
        'orig_type_loyalty', 'orig_mod_loyalty', 'mod_loyalty_broken',
        'amt_to_clean_med', 'amt_to_clean_mod_med', 'amt_to_clean_mod_max_loo', 'amt_to_ot_loo_max',
        'orig_hour_circ_dist', 'orig_min_dist_clean_h', 'clean_h_pm1_frac',
        'w0_orig_pay', 'w3_orig_m12', 'w6_orig_m12', 'pay_w4_min_amt', 'pay_w4_max_min_ratio',
        'w12_orig_ntr', 'tr_cadence_w1_over_w12', 'w12_ntr_cv', 'w6_np_drain_to_clean_med',
        'm1_fwd_ratio', 'm1_fwd_dt', 'm1_fwd_bn', 'm1_bwd_ratio', 'm1_bwd_dt', 'm1_bwd_bn',
        'orig_split_flow_ratio_w12', 'dest_split_flow_ratio_w12',
        'orig_pure_mule_cnt', 'dest_pure_mule_cnt', 'chain_total_hops',
        'up_amt_cm_med', 'up_w12_ntr', 'up_min_hdist', 'dn_is_new_pair', 'dn_loy_broken',
    ]
    for c in ctx_cols:
        s2[c] = X_v2[c].values.astype(np.float32)

    return pd.DataFrame(s2)


def main():
    t0 = time.time()
    train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    n_train = len(train_pd)
    full_pd = pd.concat([train_pd[['step', 'type', 'amount', 'nameOrig', 'nameDest']],
                         test_pd[['step', 'type', 'amount', 'nameOrig', 'nameDest']]], ignore_index=True)

    X_v2 = pl.read_parquet(f"{DATA_DIR}/features_v2.parquet").to_pandas()
    links = pl.read_parquet(f"{DATA_DIR}/graph_links_v2.parquet").to_pandas()

    folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
    cand_mask = train_pd['type'].isin(CANDIDATE_TYPES).values
    cand_te_mask = test_pd['type'].isin(CANDIDATE_TYPES).values
    y_all = train_pd['isFraud'].values

    # Discover all saved Stage-1 v2 models
    stage1_models = [
        'lgb_v2_uni', 'lgb_v2_spec',
        'xgb_v2_uni', 'xgb_v2_spec',
        'cat_v2_uni', 'cat_v2_spec',
        'nn_v2',
    ]
    p_dict_all = {}
    oof_s1 = {}
    test_s1 = {}
    for m in stage1_models:
        oof_path = f"{OUT_DIR}/oof_{m}.npy"
        te_path = f"{OUT_DIR}/test_{m}.npy"
        if os.path.exists(oof_path) and os.path.exists(te_path):
            o = np.load(oof_path)
            t = np.load(te_path)
            o[~cand_mask] = 0.0
            t[~cand_te_mask] = 0.0
            oof_s1[m] = o
            test_s1[m] = t
            p_dict_all[m] = np.concatenate([o, t])
            ap = average_precision_score(y_all, o)
            auc = roc_auc_score(y_all, o)
            f4_ap = average_precision_score(y_all[folds == 4], o[folds == 4])
            f4_auc = roc_auc_score(y_all[folds == 4], o[folds == 4])
            print(f"  [Stage-1] {m:14s}: OOF PR-AUC={ap:.8f} | ROC-AUC={auc:.10f} || Fold4 PR-AUC={f4_ap:.8f} | Fold4 ROC-AUC={f4_auc:.10f}", flush=True)

    # Optimize TYPE-CONDITIONAL Stage-1 Out-Of-Fold Logit/Prob Blend!
    m_keys = list(oof_s1.keys())
    O_mat = np.column_stack([oof_s1[k] for k in m_keys])
    T_mat = np.column_stack([test_s1[k] for k in m_keys])
    LO_mat = safe_logit(O_mat)
    LT_mat = safe_logit(T_mat)

    oof_s1_opt = np.zeros(n_train, dtype=np.float64)
    test_s1_opt = np.zeros(len(test_pd), dtype=np.float64)

    for t_name in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
        t_tr_m = (train_pd['type'].values == t_name)
        t_te_m = (test_pd['type'].values == t_name)
        for f in range(N_FOLDS):
            tr_c = (folds != f) & t_tr_m
            va_c = (folds == f) & t_tr_m
            def loss_fn(params_v):
                w = np.maximum(params_v[:-1], 0.0)
                w = w / (np.sum(w) + 1e-12)
                alpha = np.clip(params_v[-1], 0.0, 1.0)
                p_blend = alpha * (O_mat[tr_c] @ w) + (1.0 - alpha) * expit(LO_mat[tr_c] @ w)
                return log_loss(y_all[tr_c], np.clip(p_blend, 1e-7, 1 - 1e-7))
            w0 = np.append(np.ones(len(m_keys)) / len(m_keys), 0.5)
            bounds = [(0.0, 1.0)] * (len(m_keys) + 1)
            res = minimize(loss_fn, w0, method='SLSQP', bounds=bounds)
            w_best = res.x[:-1] / np.sum(res.x[:-1])
            a_best = res.x[-1]
            oof_s1_opt[va_c] = a_best * (O_mat[va_c] @ w_best) + (1.0 - a_best) * expit(LO_mat[va_c] @ w_best)
            test_s1_opt[t_te_m] += (a_best * (T_mat[t_te_m] @ w_best) + (1.0 - a_best) * expit(LT_mat[t_te_m] @ w_best)) / N_FOLDS
            if f == N_FOLDS - 1:
                print(f"  Optimal Stage-1 weights [{t_name:8s}] (alpha={a_best:.2f}):", {k: round(float(v), 3) for k, v in zip(m_keys, w_best)}, flush=True)

    # Also pass `s1_opt` itself into p_dict_all so Stage-2 propagates the type-optimal Stage-1 consensus!
    p_dict_all['s1_type_opt'] = np.concatenate([oof_s1_opt, test_s1_opt])

    evaluate_predictions(train_pd, oof_s1_opt, folds, label="Stage-1 Type-Conditional Multi-Family Ensemble")

    # Build Stage-2 Graph Belief Propagation Features!
    print("\nBuilding Stage-2 Graph Belief Propagation features...", flush=True)
    X_s2_all = build_stage2_features(full_pd, X_v2, links, p_dict_all)
    X_s2_tr = X_s2_all.iloc[:n_train]
    X_s2_te = X_s2_all.iloc[n_train:]
    print(f"Stage-2 matrix shape: {X_s2_all.shape}", flush=True)

    # Train 3 Diverse Stage-2 Meta-Models (Regularized LightGBM + Shallow XGBoost + Shallow CatBoost)!
    oof_s2_lgb = np.zeros(n_train, dtype=np.float64)
    test_s2_lgb = np.zeros(len(test_pd), dtype=np.float64)

    oof_s2_xgb = np.zeros(n_train, dtype=np.float64)
    test_s2_xgb = np.zeros(len(test_pd), dtype=np.float64)

    oof_s2_cat = np.zeros(n_train, dtype=np.float64)
    test_s2_cat = np.zeros(len(test_pd), dtype=np.float64)

    s2_lgb_params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'learning_rate': 0.02,
        'num_leaves': 31,
        'max_depth': 6,
        'min_child_samples': 40,
        'subsample': 0.85,
        'subsample_freq': 1,
        'colsample_bytree': 0.75,
        'reg_alpha': 1.5,
        'reg_lambda': 5.0,
        'n_jobs': -1,
        'random_state': 2026,
        'verbose': -1,
    }

    s2_xgb_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'tree_method': 'hist',
        'nthread': -1,
        'learning_rate': 0.02,
        'max_depth': 5,
        'min_child_weight': 8.0,
        'subsample': 0.85,
        'colsample_bytree': 0.75,
        'reg_alpha': 1.5,
        'reg_lambda': 5.0,
        'seed': 2026,
    }

    dte_s2_xgb = xgb.DMatrix(X_s2_te.loc[cand_te_mask])

    for f in range(N_FOLDS):
        tr_idx = (folds != f) & cand_mask
        va_idx = (folds == f) & cand_mask

        # 1) Stage-2 LightGBM
        dtr = lgb.Dataset(X_s2_tr.loc[tr_idx], label=y_all[tr_idx])
        dva = lgb.Dataset(X_s2_tr.loc[va_idx], label=y_all[va_idx], reference=dtr)
        bst_l = lgb.train(s2_lgb_params, dtr, num_boost_round=1500, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(80, verbose=False)])
        oof_s2_lgb[va_idx] = bst_l.predict(X_s2_tr.loc[va_idx], num_iteration=bst_l.best_iteration)
        test_s2_lgb[cand_te_mask] += bst_l.predict(X_s2_te.loc[cand_te_mask], num_iteration=bst_l.best_iteration) / N_FOLDS

        # 2) Stage-2 XGBoost CUDA
        dx_tr = xgb.DMatrix(X_s2_tr.loc[tr_idx], label=y_all[tr_idx].astype(np.float32))
        dx_va = xgb.DMatrix(X_s2_tr.loc[va_idx], label=y_all[va_idx].astype(np.float32))
        bst_x = xgb.train(s2_xgb_params, dx_tr, num_boost_round=1500, evals=[(dx_va, 'val')],
                          early_stopping_rounds=80, verbose_eval=False)
        oof_s2_xgb[va_idx] = bst_x.predict(dx_va, iteration_range=(0, bst_x.best_iteration + 1))
        test_s2_xgb[cand_te_mask] += bst_x.predict(dte_s2_xgb, iteration_range=(0, bst_x.best_iteration + 1)) / N_FOLDS

        # 3) Stage-2 CatBoost GPU Oblivious Meta-Trees
        cb = CatBoostClassifier(
            iterations=2000, learning_rate=0.03, depth=6, l2_leaf_reg=8.0,
            loss_function='Logloss', eval_metric='Logloss', task_type='GPU',
            random_seed=2026 + f, verbose=False
        )
        cb.fit(X_s2_tr.loc[tr_idx], y_all[tr_idx], eval_set=(X_s2_tr.loc[va_idx], y_all[va_idx]),
               early_stopping_rounds=100, verbose=False)
        oof_s2_cat[va_idx] = cb.predict_proba(X_s2_tr.loc[va_idx])[:, 1]
        test_s2_cat[cand_te_mask] += cb.predict_proba(X_s2_te.loc[cand_te_mask])[:, 1] / N_FOLDS

    evaluate_predictions(train_pd, oof_s2_lgb, folds, label="Stage-2 Graph Belief LightGBM")
    evaluate_predictions(train_pd, oof_s2_xgb, folds, label="Stage-2 Graph Belief XGBoost")
    evaluate_predictions(train_pd, oof_s2_cat, folds, label="Stage-2 Graph Belief CatBoost")

    # Final Grand Ensemble: TYPE-CONDITIONAL Out-of-Fold Optimized Combination of Stage-1 Opt + 3 Stage-2 Graph Meta-Models!
    cand_ens_oof = np.column_stack([oof_s1_opt, oof_s2_lgb, oof_s2_xgb, oof_s2_cat])
    cand_ens_test = np.column_stack([test_s1_opt, test_s2_lgb, test_s2_xgb, test_s2_cat])
    cand_ens_lo = safe_logit(cand_ens_oof)
    cand_ens_lt = safe_logit(cand_ens_test)

    final_oof = np.zeros(n_train, dtype=np.float64)
    final_test = np.zeros(len(test_pd), dtype=np.float64)

    for t_name in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
        t_tr_m = (train_pd['type'].values == t_name)
        t_te_m = (test_pd['type'].values == t_name)
        for f in range(N_FOLDS):
            tr_c = (folds != f) & t_tr_m
            va_c = (folds == f) & t_tr_m
            def meta_loss(params_vec):
                w = np.maximum(params_vec[:4], 0.0)
                w = w / (np.sum(w) + 1e-12)
                alpha = np.clip(params_vec[4], 0.0, 1.0)
                p_b = alpha * (cand_ens_oof[tr_c] @ w) + (1.0 - alpha) * expit(cand_ens_lo[tr_c] @ w)
                return log_loss(y_all[tr_c], np.clip(p_b, 1e-7, 1 - 1e-7))
            init_v = np.array([0.25, 0.25, 0.25, 0.25, 0.50])
            bnds = [(0.0, 1.0)] * 5
            res = minimize(meta_loss, init_v, method='SLSQP', bounds=bnds)
            w = res.x[:4] / np.sum(res.x[:4])
            alpha = res.x[4]
            final_oof[va_c] = alpha * (cand_ens_oof[va_c] @ w) + (1.0 - alpha) * expit(cand_ens_lo[va_c] @ w)
            final_test[t_te_m] += (alpha * (cand_ens_test[t_te_m] @ w) + (1.0 - alpha) * expit(cand_ens_lt[t_te_m] @ w)) / N_FOLDS
            if f == N_FOLDS - 1:
                print(f"  Final Grand Ensemble [{t_name:8s}]: s1={w[0]:.3f}, s2_lgb={w[1]:.3f}, s2_xgb={w[2]:.3f}, s2_cat={w[3]:.3f}, alpha={alpha:.3f}", flush=True)

    evaluate_predictions(train_pd, final_oof, folds, label="FINAL GRAND ENSEMBLE (Stage-1 + Stage-2 Graph Belief)")

    # Apply CV-verified Smooth Right-Horizon Censoring Blend on final 24 hours of test (step > 695)!
    tail_cens_path = f"{OUT_DIR}/test_tail_censored_lgb.npy"
    final_test_horizon = final_test.copy()
    if os.path.exists(tail_cens_path):
        tail_preds = np.load(tail_cens_path)
        rem_hours = (719.0 - test_pd['step'].values).astype(np.float64)
        w_cens = 0.55 * np.clip((24.0 - rem_hours) / 24.0, 0.0, 1.0)
        # Only on TRANSFER and CASH_OUT where forward pass-through censoring occurs (PAYMENT bursts are <=3h!)
        tc_te = test_pd['type'].isin(['TRANSFER', 'CASH_OUT']).values & (w_cens > 0)
        final_test_horizon[tc_te] = (
            (1.0 - w_cens[tc_te]) * final_test[tc_te] + w_cens[tc_te] * tail_preds[tc_te]
        )
        print(f"  Applied smooth right-horizon censoring correction to {tc_te.sum()} tail TRANSFER/CASH_OUT test rows!", flush=True)

    np.save(f"{OUT_DIR}/oof_stage2_final.npy", final_oof)
    np.save(f"{OUT_DIR}/test_stage2_final.npy", final_test)
    np.save(f"{OUT_DIR}/test_grand_horizon_final.npy", final_test_horizon)

    print("\n=== FINAL ERROR DIAGNOSTICS ===", flush=True)
    print("Positives (4797) with pred > 0.50:", (final_oof[y_all==1] > 0.50).sum())
    print("Positives with pred < 0.05:", (final_oof[y_all==1] < 0.05).sum())
    print("Positives with pred < 0.005:", (final_oof[y_all==1] < 0.005).sum())
    print("Negatives with pred > 0.50:", (final_oof[y_all==0] > 0.50).sum())
    print("Negatives with pred > 0.90:", (final_oof[y_all==0] > 0.90).sum())
    print(f"Total Stage-2 elapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
