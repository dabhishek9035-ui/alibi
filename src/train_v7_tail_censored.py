import json
import os
import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from features_v2 import build_forensic_features_v2
from features_v4 import compute_v3_v4_addons
from features_v5_champ import (
    compute_mule_companion_windows, compute_stationary_wallet_ratios,
    compute_split_merge_flags, compute_solo_surprise_composites
)
from features_v7 import build_v7_features_and_links
from reputation_v7 import compute_nested_reputation_v7
from validation import assign_time_folds, CANDIDATE_TYPES, N_FOLDS

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"


def build_v7_slice(sub_df: pd.DataFrame):
    X_v2, _ = build_forensic_features_v2(sub_df, verbose=False)
    X_v4, links4 = compute_v3_v4_addons(sub_df, X_v2, verbose=False)
    add5 = {}
    add5.update(compute_mule_companion_windows(sub_df, X_v4, links4))
    add5.update(compute_stationary_wallet_ratios(sub_df, X_v4))
    add5.update(compute_split_merge_flags(sub_df, X_v4))
    add5.update(compute_solo_surprise_composites(sub_df, X_v4))
    X5_sub = pd.concat([X_v4, pd.DataFrame(add5)], axis=1)
    X7_sub, links7_sub = build_v7_features_and_links(sub_df, X5_sub, links4, verbose=False)
    return X7_sub, links7_sub


def _build_causal_history_index(
    df_all: pd.DataFrame, links7: pd.DataFrame, X7: pd.DataFrame,
    p_all: np.ndarray, valid_ev_mask: np.ndarray
):
    """Builds sorted prefix-cummax arrays for O(N log N) causal lookup before step cutoff."""
    t_arr = df_all['type'].values
    steps = df_all['step'].values.astype(np.int64)
    origs = df_all['nameOrig'].values.astype(np.int64)
    dests = df_all['nameDest'].values.astype(np.int64)

    is_tr = (t_arr == 'TRANSFER')
    is_tc = is_tr | (t_arr == 'CASH_OUT')
    is_pt_out = (
        (links7['hung7_prev_tx'].values >= 0) |
        (links7['hung_prev_tx'].values >= 0) |
        (X7['pt_split_out'].values == 1) |
        (X7['pt_merge_out'].values == 1)
    )

    # True-mule event stream: dest(TRANSFER) U orig(PT_OUT)
    m_d = valid_ev_mask & is_tr
    m_o_pt = valid_ev_mask & is_tc & is_pt_out
    tm_a = np.concatenate([dests[m_d], origs[m_o_pt]]).astype(np.int64)
    tm_s = np.concatenate([steps[m_d], steps[m_o_pt]]).astype(np.int64)
    tm_p = np.concatenate([p_all[m_d], p_all[m_o_pt]]).astype(np.float32)

    # Orig event stream: orig(TRANSFER | CASH_OUT)
    m_o = valid_ev_mask & is_tc
    or_a = origs[m_o].astype(np.int64)
    or_s = steps[m_o].astype(np.int64)
    or_p = p_all[m_o].astype(np.float32)

    def _prep(a, s, p):
        if len(a) == 0:
            return a, s, p, np.array([], dtype=np.int64)
        ord_idx = np.lexsort((p, s, a))
        sa, ss, sp = a[ord_idx], s[ord_idx], p[ord_idx]
        # Prefix max within each account
        cmax = sp.copy()
        for k in range(1, len(cmax)):
            if sa[k] == sa[k - 1] and cmax[k - 1] > cmax[k]:
                cmax[k] = cmax[k - 1]
        keys = sa * 10000 + ss
        return sa, ss, cmax, keys

    return _prep(tm_a, tm_s, tm_p), _prep(or_a, or_s, or_p)


def _query_causal_max(prep_tuple, q_accts: np.ndarray, q_cutoff_steps: np.ndarray) -> np.ndarray:
    sa, _, cmax, keys = prep_tuple
    n = len(q_accts)
    out = np.zeros(n, dtype=np.float32)
    if len(sa) == 0:
        return out
    q_cutoff_safe = np.maximum(q_cutoff_steps, 0)
    pos = np.searchsorted(keys, q_accts * 10000 + q_cutoff_safe, side='left') - 1
    pos_c = np.maximum(pos, 0)
    ok = (pos >= 0) & (sa[pos_c] == q_accts)
    out[ok] = cmax[pos_c[ok]]
    return out


def compute_causal_hist_features(
    prep_tm, prep_or, origs: np.ndarray, dests: np.ndarray,
    types: np.ndarray, cutoff_steps: np.ndarray
) -> np.ndarray:
    tm_dest = _query_causal_max(prep_tm, dests, cutoff_steps)
    tm_orig = _query_causal_max(prep_tm, origs, cutoff_steps)
    is_tr = (types == 'TRANSFER')
    is_co = (types == 'CASH_OUT')
    hist_true_mule_p1_max = np.where(is_tr, tm_dest, np.where(is_co, tm_orig, 0.0)).astype(np.float32)
    hist_orig_p1_max = _query_causal_max(prep_or, origs, cutoff_steps).astype(np.float32)
    return np.column_stack([hist_true_mule_p1_max, hist_orig_p1_max])


def main():
    t0 = time.time()
    train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    full_pd = pd.concat([
        train_pd[['step', 'type', 'amount', 'nameOrig', 'nameDest']],
        test_pd[['step', 'type', 'amount', 'nameOrig', 'nameDest']]
    ], ignore_index=True)
    n_tr, n_te = len(train_pd), len(test_pd)

    X7_df = pl.read_parquet(f"{DATA_DIR}/features_v7.parquet")
    base_cols = X7_df.columns
    X7_pd = X7_df.to_pandas()
    X_base = X7_pd.to_numpy().astype(np.float32)
    L7 = pl.read_parquet(f"{DATA_DIR}/graph_links_v7.parquet").to_pandas()

    full_origs = full_pd['nameOrig'].values.astype(np.int64)
    full_dests = full_pd['nameDest'].values.astype(np.int64)
    full_steps = full_pd['step'].values.astype(np.int64)
    full_types = full_pd['type'].values
    type_ids_all = X_base[:, base_cols.index('type_id')].astype(np.int8)
    enp_all = X_base[:, base_cols.index('is_eff_new_pair')].astype(np.int32)
    clean_pair = (
        X_base[:, base_cols.index('orig_clean_tx_cnt')],
        X_base[:, base_cols.index('dest_clean_tx_cnt')],
    )

    folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
    cand_tr = train_pd['type'].isin(CANDIDATE_TYPES).values
    cand_te = test_pd['type'].isin(CANDIDATE_TYPES).values
    y_tr = train_pd['isFraud'].values.astype(np.int32)

    oof_p1_iso = np.load(f"{OUT_DIR}/oof_p1_v7_iso.npy")
    te_p1_iso = np.load(f"{OUT_DIR}/test_p1_v7_iso.npy")
    p1_all = np.concatenate([oof_p1_iso, te_p1_iso])

    rep_f4 = compute_nested_reputation_v7(full_origs, full_dests, full_steps, type_ids_all, enp_all, clean_pair, L7, y_tr, folds, outer_val_fold=4)
    rep_full = compute_nested_reputation_v7(full_origs, full_dests, full_steps, type_ids_all, enp_all, clean_pair, L7, y_tr, folds, outer_val_fold=None)

    # Causal Stage-1 historical indices:
    # 1) Fold-4 validation mode: strictly exclude folds == 4 & test
    valid_f4_ev = np.zeros(n_tr + n_te, dtype=bool)
    valid_f4_ev[:n_tr] = (folds != 4)
    prep_tm_f4, prep_or_f4 = _build_causal_history_index(full_pd, L7, X7_pd, p1_all, valid_f4_ev)

    # 2) Full mode: train + test up to step < 695 (we query with cutoff < step-24 or < 695)
    valid_full_ev = np.ones(n_tr + n_te, dtype=bool)
    prep_tm_full, prep_or_full = _build_causal_history_index(full_pd, L7, X7_pd, p1_all, valid_full_ev)

    # Build 5 genuinely right-censored slices at step <= 100, 201, 302, 403, 503
    cens_X_list, cens_rids, cens_y, cens_f = [], [], [], []
    cens_has_dn, cens_has_up, cens_is_unl_tr, cens_is_unl_co, cens_end_s = [], [], [], [], []
    fold_ends = [100, 201, 302, 403, 503]
    for f, end_s in enumerate(fold_ends):
        sub_mask = train_pd['step'].values <= end_s
        orig_rids = np.flatnonzero(sub_mask)
        sub_df = train_pd.loc[sub_mask, ['step', 'type', 'amount', 'nameOrig', 'nameDest']].reset_index(drop=True)
        X7_sub, L7_sub = build_v7_slice(sub_df)

        tail_local = (sub_df['step'].values >= (end_s - 24)) & (sub_df['type'].isin(CANDIDATE_TYPES).values)
        cens_X_list.append(X7_sub.loc[tail_local, base_cols].to_numpy().astype(np.float32))
        cens_rids.append(orig_rids[tail_local])
        cens_y.append(y_tr[orig_rids[tail_local]])
        cens_f.append(np.full(tail_local.sum(), f, dtype=np.int32))
        cens_end_s.append(np.full(tail_local.sum(), end_s, dtype=np.int64))
        cens_has_dn.append((L7_sub['link_fwd'].values[tail_local] >= 0) | (L7_sub['hung7_next_tx'].values[tail_local] >= 0))
        cens_has_up.append((L7_sub['link_bwd'].values[tail_local] >= 0) | (L7_sub['hung7_prev_tx'].values[tail_local] >= 0))
        unl_tr_loc = (
            (sub_df['type'].values[tail_local] == 'TRANSFER') &
            (L7_sub['hung7_next_tx'].values[tail_local] < 0) &
            (X7_sub['pt_split_in'].values[tail_local] == 0)
        )
        unl_co_loc = (
            (sub_df['type'].values[tail_local] == 'CASH_OUT') &
            (L7_sub['hung7_prev_tx'].values[tail_local] < 0) &
            (L7_sub['hung_prev_tx'].values[tail_local] < 0) &
            (X7_sub['pt_split_out'].values[tail_local] == 0) &
            (X7_sub['pt_merge_out'].values[tail_local] == 0)
        )
        cens_is_unl_tr.append(unl_tr_loc)
        cens_is_unl_co.append(unl_co_loc)
        print(f"  Built v7 censored slice {f} (end={end_s}): rows={tail_local.sum()}, unl_tr={unl_tr_loc.sum()}, unl_co={unl_co_loc.sum()}, pos={cens_y[-1].sum()}", flush=True)

    X_cens_base = np.vstack(cens_X_list)
    rids_cens = np.concatenate(cens_rids)
    y_cens = np.concatenate(cens_y)
    f_cens = np.concatenate(cens_f)
    end_s_cens = np.concatenate(cens_end_s)
    has_dn_cens = np.concatenate(cens_has_dn)
    has_up_cens = np.concatenate(cens_has_up)
    is_unl_tr_cens = np.concatenate(cens_is_unl_tr)
    is_unl_co_cens = np.concatenate(cens_is_unl_co)

    def attach_cens_rep_and_hist(rep_source: np.ndarray, prep_tm, prep_or) -> np.ndarray:
        rc = rep_source[rids_cens].copy()
        no_dn = ~has_dn_cens
        no_up = ~has_up_cens
        rc[no_dn, 16] = -1.0
        rc[no_dn, 17] = -1.0
        rc[no_dn, 19] = -1.0
        rc[no_dn, 20] = np.where(rc[no_dn, 18] >= 0, rc[no_dn, 18], -1.0)
        rc[no_dn & no_up, 24] = -1.0
        rc[no_dn & no_up, 25] = -1.0
        rc[no_dn & no_up, 26] = -1.0
        hist = compute_causal_hist_features(
            prep_tm, prep_or,
            full_origs[rids_cens], full_dests[rids_cens], full_types[rids_cens],
            end_s_cens - 24
        )
        return np.hstack([X_cens_base, rc, hist])

    def attach_uncens_rep_and_hist(mask_b: np.ndarray, rep_source: np.ndarray, prep_tm, prep_or, cutoff_arr: np.ndarray) -> np.ndarray:
        hist = compute_causal_hist_features(
            prep_tm, prep_or,
            full_origs[mask_b], full_dests[mask_b], full_types[mask_b],
            cutoff_arr
        )
        return np.hstack([X_base[mask_b], rep_source[mask_b], hist])

    # Validate on Fold 4 truncated tail (steps 479..503 truncated at 503)
    X_cens_f4 = attach_cens_rep_and_hist(rep_f4, prep_tm_f4, prep_or_f4)
    va_m4 = (f_cens == 4)
    va_tail_X = X_cens_f4[va_m4]
    va_tail_y = y_cens[va_m4]
    va_unl_tr_m = is_unl_tr_cens[va_m4]
    va_unl_co_m = is_unl_co_cens[va_m4]

    tr_base_m = np.zeros(n_tr + n_te, dtype=bool)
    tr_base_m[:n_tr] = (folds != 4) & cand_tr
    X_uncens_tr4 = attach_uncens_rep_and_hist(tr_base_m, rep_f4, prep_tm_f4, prep_or_f4, full_steps[tr_base_m] - 24)
    y_uncens_tr4 = y_tr[(folds != 4) & cand_tr]

    slice_w4 = np.where(is_unl_tr_cens[f_cens != 4], 6.0, 3.0).astype(np.float32)
    tr_cens_X4 = np.vstack([X_uncens_tr4, X_cens_f4[f_cens != 4]])
    tr_cens_y4 = np.concatenate([y_uncens_tr4, y_cens[f_cens != 4]])
    tr_cens_w4 = np.concatenate([np.ones(len(y_uncens_tr4), dtype=np.float32), slice_w4])

    lgb_p = {
        'objective': 'binary', 'metric': 'binary_logloss', 'learning_rate': 0.025,
        'num_leaves': 63, 'min_child_samples': 25, 'subsample': 0.85, 'subsample_freq': 1,
        'colsample_bytree': 0.72, 'reg_alpha': 0.7, 'reg_lambda': 3.0, 'n_jobs': 8,
        'random_state': 7942, 'verbose': -1,
    }
    bst_uncens = lgb.train(lgb_p, lgb.Dataset(X_uncens_tr4, label=y_uncens_tr4), num_boost_round=850)
    p_uncens_va = bst_uncens.predict(va_tail_X)

    bst_cens_lgb = lgb.train(lgb_p, lgb.Dataset(tr_cens_X4, label=tr_cens_y4, weight=tr_cens_w4), num_boost_round=900)
    p_cens_lgb_va = bst_cens_lgb.predict(va_tail_X)

    cb_cens = CatBoostClassifier(
        iterations=1500, learning_rate=0.035, depth=7, l2_leaf_reg=5.5,
        loss_function='Logloss', task_type='GPU', random_seed=7942, verbose=False
    )
    cb_cens.fit(tr_cens_X4, tr_cens_y4, sample_weight=tr_cens_w4, verbose=False)
    p_cens_cat_va = cb_cens.predict_proba(va_tail_X)[:, 1]
    p_cens_ens_va = 0.50 * p_cens_lgb_va + 0.50 * p_cens_cat_va

    pr_all_u = float(average_precision_score(va_tail_y, p_uncens_va))
    roc_all_u = float(roc_auc_score(va_tail_y, p_uncens_va))
    pr_all_c = float(average_precision_score(va_tail_y, p_cens_ens_va))
    roc_all_c = float(roc_auc_score(va_tail_y, p_cens_ens_va))

    pr_utr_u = float(average_precision_score(va_tail_y[va_unl_tr_m], p_uncens_va[va_unl_tr_m]))
    roc_utr_u = float(roc_auc_score(va_tail_y[va_unl_tr_m], p_uncens_va[va_unl_tr_m]))
    pr_utr_c = float(average_precision_score(va_tail_y[va_unl_tr_m], p_cens_ens_va[va_unl_tr_m]))
    roc_utr_c = float(roc_auc_score(va_tail_y[va_unl_tr_m], p_cens_ens_va[va_unl_tr_m]))

    pr_uco_u = float(average_precision_score(va_tail_y[va_unl_co_m], p_uncens_va[va_unl_co_m]))
    roc_uco_u = float(roc_auc_score(va_tail_y[va_unl_co_m], p_uncens_va[va_unl_co_m]))
    pr_uco_c = float(average_precision_score(va_tail_y[va_unl_co_m], p_cens_ens_va[va_unl_co_m]))
    roc_uco_c = float(roc_auc_score(va_tail_y[va_unl_co_m], p_cens_ens_va[va_unl_co_m]))

    print("\n=== V7 RIGHT-HORIZON CENSORED VALIDATION (Fold 4 Truncated at step=503) ===", flush=True)
    print(f"  ALL Tail (n={len(va_tail_y)}, pos={va_tail_y.sum()}):")
    print(f"    Uncensored v7 LGB     : PR={pr_all_u:.8f} | ROC={roc_all_u:.10f}")
    print(f"    Censored v7 LGB+Cat   : PR={pr_all_c:.8f} | ROC={roc_all_c:.10f}")
    print(f"  UNLINKED TRANSFER Tail ONLY (n={va_unl_tr_m.sum()}, pos={va_tail_y[va_unl_tr_m].sum()}):")
    print(f"    Uncensored v7 LGB     : PR={pr_utr_u:.8f} | ROC={roc_utr_u:.10f}")
    print(f"    Censored v7 LGB+Cat   : PR={pr_utr_c:.8f} | ROC={roc_utr_c:.10f}")
    print(f"  UNLINKED CASH_OUT Tail ONLY (n={va_unl_co_m.sum()}, pos={va_tail_y[va_unl_co_m].sum()}):")
    print(f"    Uncensored v7 LGB     : PR={pr_uco_u:.8f} | ROC={roc_uco_u:.10f}")
    print(f"    Censored v7 LGB+Cat   : PR={pr_uco_c:.8f} | ROC={roc_uco_c:.10f}", flush=True)

    metrics_dict = {
        'all_uncens': {'pr': pr_all_u, 'roc': roc_all_u},
        'all_cens': {'pr': pr_all_c, 'roc': roc_all_c},
        'unl_tr_uncens': {'pr': pr_utr_u, 'roc': roc_utr_u},
        'unl_tr_cens': {'pr': pr_utr_c, 'roc': roc_utr_c},
        'unl_co_uncens': {'pr': pr_uco_u, 'roc': roc_uco_u},
        'unl_co_cens': {'pr': pr_uco_c, 'roc': roc_uco_c},
        'cens_beats_uncens_unl_tr': (pr_utr_c > pr_utr_u) and (roc_utr_c >= roc_utr_u),
        'cens_beats_uncens_unl_co': (pr_uco_c > pr_uco_u) and (roc_uco_c > roc_uco_u),
    }
    with open(f"{OUT_DIR}/val_f4_v7_tail_metrics.json", "w") as fp:
        json.dump(metrics_dict, fp, indent=2)
    np.save(f"{OUT_DIR}/val_f4_v7_tail_censored.npy", p_cens_ens_va)
    np.save(f"{OUT_DIR}/val_f4_v7_tail_rids.npy", rids_cens[va_m4])

    # Full 5-Fold + 5-Slice Retrain for Test Right-Horizon Tail
    X_cens_full = attach_cens_rep_and_hist(rep_full, prep_tm_full, prep_or_full)
    full_cand_m = np.zeros(n_tr + n_te, dtype=bool)
    full_cand_m[:n_tr] = cand_tr
    X_uncens_full = attach_uncens_rep_and_hist(full_cand_m, rep_full, prep_tm_full, prep_or_full, full_steps[full_cand_m] - 24)
    slice_w_full = np.where(is_unl_tr_cens, 6.0, 3.0).astype(np.float32)

    full_tr_X = np.vstack([X_uncens_full, X_cens_full])
    full_tr_y = np.concatenate([y_tr[cand_tr], y_cens])
    full_tr_w = np.concatenate([np.ones(cand_tr.sum(), dtype=np.float32), slice_w_full])

    te_cand_m = np.zeros(n_tr + n_te, dtype=bool)
    te_cand_m[n_tr:] = cand_te
    te_cutoffs = np.minimum(full_steps[te_cand_m] - 24, 695)
    X_te_cand = attach_uncens_rep_and_hist(te_cand_m, rep_full, prep_tm_full, prep_or_full, te_cutoffs)

    te_tail_lgb = np.zeros(n_te, dtype=np.float64)
    te_tail_cat = np.zeros(n_te, dtype=np.float64)
    for sd in [7951, 7952]:
        bl = lgb.train({**lgb_p, 'random_state': sd}, lgb.Dataset(full_tr_X, label=full_tr_y, weight=full_tr_w), num_boost_round=900)
        te_tail_lgb[cand_te] += bl.predict(X_te_cand) / 2.0

        bc = CatBoostClassifier(
            iterations=1500, learning_rate=0.035, depth=7, l2_leaf_reg=5.5,
            loss_function='Logloss', task_type='GPU', random_seed=sd, verbose=False
        )
        bc.fit(full_tr_X, full_tr_y, sample_weight=full_tr_w, verbose=False)
        te_tail_cat[cand_te] += bc.predict_proba(X_te_cand)[:, 1] / 2.0

    te_tail_v7 = 0.50 * te_tail_lgb + 0.50 * te_tail_cat
    np.save(f"{OUT_DIR}/test_v7_tail_censored.npy", te_tail_v7)
    print(f"Saved models/test_v7_tail_censored.npy & models/val_f4_v7_tail_metrics.json in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
