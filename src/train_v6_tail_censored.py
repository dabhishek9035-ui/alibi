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
from features_v6_champ import build_v6_features_and_links
from reputation_v6 import compute_nested_reputation_v6
from validation import assign_time_folds, CANDIDATE_TYPES, N_FOLDS

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"


def build_v6_slice(sub_df: pd.DataFrame):
    X_v2, _ = build_forensic_features_v2(sub_df, verbose=False)
    X_v4, links4 = compute_v3_v4_addons(sub_df, X_v2, verbose=False)
    add5 = {}
    add5.update(compute_mule_companion_windows(sub_df, X_v4, links4))
    add5.update(compute_stationary_wallet_ratios(sub_df, X_v4))
    add5.update(compute_split_merge_flags(sub_df, X_v4))
    add5.update(compute_solo_surprise_composites(sub_df, X_v4))
    X5_sub = pd.concat([X_v4, pd.DataFrame(add5)], axis=1)
    X6_sub, links6_sub = build_v6_features_and_links(sub_df, X5_sub, links4, verbose=False)
    return X6_sub, links6_sub


def main():
    t0 = time.time()
    train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    n_tr, n_te = len(train_pd), len(test_pd)

    X6_df = pl.read_parquet(f"{DATA_DIR}/features_v6_champ.parquet")
    base_cols = X6_df.columns
    X_base = X6_df.to_numpy().astype(np.float32)
    L6 = pl.read_parquet(f"{DATA_DIR}/graph_links_v6.parquet").to_pandas()

    full_origs = np.concatenate([train_pd['nameOrig'].values, test_pd['nameOrig'].values]).astype(np.int64)
    full_dests = np.concatenate([train_pd['nameDest'].values, test_pd['nameDest'].values]).astype(np.int64)
    full_steps = np.concatenate([train_pd['step'].values, test_pd['step'].values]).astype(np.int64)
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

    rep_f4 = compute_nested_reputation_v6(full_origs, full_dests, full_steps, type_ids_all, enp_all, clean_pair, L6, y_tr, folds, outer_val_fold=4)
    rep_full = compute_nested_reputation_v6(full_origs, full_dests, full_steps, type_ids_all, enp_all, clean_pair, L6, y_tr, folds, outer_val_fold=None)

    # Build 5 genuinely right-censored 339-base-feature slices at step <= 100, 201, 302, 403, 503
    cens_X_list, cens_rids, cens_y, cens_f, cens_has_dn, cens_has_up, cens_is_unl_tr = [], [], [], [], [], [], []
    fold_ends = [100, 201, 302, 403, 503]
    for f, end_s in enumerate(fold_ends):
        sub_mask = train_pd['step'].values <= end_s
        orig_rids = np.flatnonzero(sub_mask)
        sub_df = train_pd.loc[sub_mask, ['step', 'type', 'amount', 'nameOrig', 'nameDest']].reset_index(drop=True)
        X6_sub, L6_sub = build_v6_slice(sub_df)

        tail_local = (sub_df['step'].values >= (end_s - 24)) & (sub_df['type'].isin(CANDIDATE_TYPES).values)
        cens_X_list.append(X6_sub.loc[tail_local, base_cols].to_numpy().astype(np.float32))
        cens_rids.append(orig_rids[tail_local])
        cens_y.append(y_tr[orig_rids[tail_local]])
        cens_f.append(np.full(tail_local.sum(), f, dtype=np.int32))
        cens_has_dn.append((L6_sub['link_fwd'].values[tail_local] >= 0) | (L6_sub['hung6_next_tx'].values[tail_local] >= 0))
        cens_has_up.append((L6_sub['link_bwd'].values[tail_local] >= 0) | (L6_sub['hung6_prev_tx'].values[tail_local] >= 0))
        unl_tr_loc = (
            (sub_df['type'].values[tail_local] == 'TRANSFER') &
            (L6_sub['hung6_next_tx'].values[tail_local] < 0) &
            (X6_sub['pt_split_in'].values[tail_local] == 0)
        )
        cens_is_unl_tr.append(unl_tr_loc)
        print(f"  Built v6 censored slice {f} (end={end_s}): rows={tail_local.sum()}, unl_tr={unl_tr_loc.sum()}, pos={cens_y[-1].sum()}", flush=True)

    X_cens_base = np.vstack(cens_X_list)
    rids_cens = np.concatenate(cens_rids)
    y_cens = np.concatenate(cens_y)
    f_cens = np.concatenate(cens_f)
    has_dn_cens = np.concatenate(cens_has_dn)
    has_up_cens = np.concatenate(cens_has_up)
    is_unl_tr_cens = np.concatenate(cens_is_unl_tr)

    def attach_cens_rep(rep_source: np.ndarray) -> np.ndarray:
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
        return np.hstack([X_cens_base, rc])

    # Validate on Fold 4 truncated tail (steps 479..503 truncated at 503!)
    X_cens_f4 = attach_cens_rep(rep_f4)
    va_m4 = (f_cens == 4)
    va_tail_X = X_cens_f4[va_m4]
    va_tail_y = y_cens[va_m4]
    va_unl_tr_m = is_unl_tr_cens[va_m4]

    tr_base_m = (folds != 4) & cand_tr
    X_uncens_tr4 = np.hstack([X_base[:n_tr][tr_base_m], rep_f4[:n_tr][tr_base_m]])
    y_uncens_tr4 = y_tr[tr_base_m]

    # Focus slice sample weights more strongly on unlinked TRANSFERs in censored slices!
    slice_w4 = np.where(is_unl_tr_cens[f_cens != 4], 6.0, 3.0).astype(np.float32)
    tr_cens_X4 = np.vstack([X_uncens_tr4, X_cens_f4[f_cens != 4]])
    tr_cens_y4 = np.concatenate([y_uncens_tr4, y_cens[f_cens != 4]])
    tr_cens_w4 = np.concatenate([np.ones(len(y_uncens_tr4), dtype=np.float32), slice_w4])

    lgb_p = {
        'objective': 'binary', 'metric': 'binary_logloss', 'learning_rate': 0.025,
        'num_leaves': 63, 'min_child_samples': 25, 'subsample': 0.85, 'subsample_freq': 1,
        'colsample_bytree': 0.72, 'reg_alpha': 0.7, 'reg_lambda': 3.0, 'n_jobs': 8,
        'random_state': 6942, 'verbose': -1,
    }
    bst_uncens = lgb.train(lgb_p, lgb.Dataset(X_uncens_tr4, label=y_uncens_tr4), num_boost_round=850)
    p_uncens_va = bst_uncens.predict(va_tail_X)

    bst_cens_lgb = lgb.train(lgb_p, lgb.Dataset(tr_cens_X4, label=tr_cens_y4, weight=tr_cens_w4), num_boost_round=900)
    p_cens_lgb_va = bst_cens_lgb.predict(va_tail_X)

    cb_cens = CatBoostClassifier(
        iterations=1500, learning_rate=0.035, depth=7, l2_leaf_reg=5.5,
        loss_function='Logloss', task_type='GPU', random_seed=6942, verbose=False
    )
    cb_cens.fit(tr_cens_X4, tr_cens_y4, sample_weight=tr_cens_w4, verbose=False)
    p_cens_cat_va = cb_cens.predict_proba(va_tail_X)[:, 1]
    p_cens_ens_va = 0.50 * p_cens_lgb_va + 0.50 * p_cens_cat_va

    print("\n=== V6 RIGHT-HORIZON CENSORED VALIDATION (Fold 4 Truncated at step=503) ===", flush=True)
    print(f"  ALL Tail (n={len(va_tail_y)}, pos={va_tail_y.sum()}):")
    print(f"    Uncensored v6 LGB     : PR={average_precision_score(va_tail_y, p_uncens_va):.8f} | ROC={roc_auc_score(va_tail_y, p_uncens_va):.10f}")
    print(f"    Censored v6 LGB+Cat   : PR={average_precision_score(va_tail_y, p_cens_ens_va):.8f} | ROC={roc_auc_score(va_tail_y, p_cens_ens_va):.10f}")
    print(f"  UNLINKED TRANSFER Tail ONLY (n={va_unl_tr_m.sum()}, pos={va_tail_y[va_unl_tr_m].sum()}):")
    print(f"    Uncensored v6 LGB     : PR={average_precision_score(va_tail_y[va_unl_tr_m], p_uncens_va[va_unl_tr_m]):.8f} | ROC={roc_auc_score(va_tail_y[va_unl_tr_m], p_uncens_va[va_unl_tr_m]):.10f}")
    print(f"    Censored v6 LGB+Cat   : PR={average_precision_score(va_tail_y[va_unl_tr_m], p_cens_ens_va[va_unl_tr_m]):.8f} | ROC={roc_auc_score(va_tail_y[va_unl_tr_m], p_cens_ens_va[va_unl_tr_m]):.10f}", flush=True)

    np.save(f"{OUT_DIR}/val_f4_v6_tail_censored.npy", p_cens_ens_va)
    np.save(f"{OUT_DIR}/val_f4_v6_tail_rids.npy", rids_cens[va_m4])

    # Full 5-Fold + 5-Slice Retrain for Test Right-Horizon Tail!
    X_cens_full = attach_cens_rep(rep_full)
    X_uncens_full = np.hstack([X_base[:n_tr][cand_tr], rep_full[:n_tr][cand_tr]])
    slice_w_full = np.where(is_unl_tr_cens, 6.0, 3.0).astype(np.float32)

    full_tr_X = np.vstack([X_uncens_full, X_cens_full])
    full_tr_y = np.concatenate([y_tr[cand_tr], y_cens])
    full_tr_w = np.concatenate([np.ones(cand_tr.sum(), dtype=np.float32), slice_w_full])

    X_te_cand = np.hstack([X_base[n_tr:][cand_te], rep_full[n_tr:][cand_te]])
    te_tail_lgb = np.zeros(n_te, dtype=np.float64)
    te_tail_cat = np.zeros(n_te, dtype=np.float64)

    for sd in [6951, 6952]:
        bl = lgb.train({**lgb_p, 'random_state': sd}, lgb.Dataset(full_tr_X, label=full_tr_y, weight=full_tr_w), num_boost_round=900)
        te_tail_lgb[cand_te] += bl.predict(X_te_cand) / 2.0

        bc = CatBoostClassifier(
            iterations=1500, learning_rate=0.035, depth=7, l2_leaf_reg=5.5,
            loss_function='Logloss', task_type='GPU', random_seed=sd, verbose=False
        )
        bc.fit(full_tr_X, full_tr_y, sample_weight=full_tr_w, verbose=False)
        te_tail_cat[cand_te] += bc.predict_proba(X_te_cand)[:, 1] / 2.0

    te_tail_v6 = 0.50 * te_tail_lgb + 0.50 * te_tail_cat
    np.save(f"{OUT_DIR}/test_v6_tail_censored.npy", te_tail_v6)
    print(f"Saved models/test_v6_tail_censored.npy in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
