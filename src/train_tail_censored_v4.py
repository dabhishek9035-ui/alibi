import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from features_v2 import build_forensic_features_v2
from features_v4 import compute_v3_v4_addons
from reputation_v4 import compute_nested_reputation_v4
from validation import assign_time_folds, CANDIDATE_TYPES, N_FOLDS

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"


def main():
    t0 = time.time()
    train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    n_tr = len(train_pd)
    n_te = len(test_pd)

    X_base = pl.read_parquet(f"{DATA_DIR}/features_v4_base.parquet").to_numpy().astype(np.float32)
    base_cols = pl.read_parquet(f"{DATA_DIR}/features_v4_base.parquet", n_rows=1).columns
    links_df = pl.read_parquet(f"{DATA_DIR}/graph_links_v4.parquet").to_pandas()

    full_origs = np.concatenate([train_pd['nameOrig'].values, test_pd['nameOrig'].values]).astype(np.int64)
    full_dests = np.concatenate([train_pd['nameDest'].values, test_pd['nameDest'].values]).astype(np.int64)
    full_steps = np.concatenate([train_pd['step'].values, test_pd['step'].values]).astype(np.int64)
    type_ids_all = X_base[:, base_cols.index('type_id')].astype(np.int8)
    is_np_all = X_base[:, base_cols.index('is_new_pair_24h')].astype(np.int32)

    folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
    cand_tr = train_pd['type'].isin(CANDIDATE_TYPES).values
    cand_te = test_pd['type'].isin(CANDIDATE_TYPES).values
    y_tr = train_pd['isFraud'].values.astype(np.int32)

    rep_f4 = compute_nested_reputation_v4(full_origs, full_dests, full_steps, type_ids_all, is_np_all, links_df, y_tr, folds, outer_val_fold=4)
    rep_full = compute_nested_reputation_v4(full_origs, full_dests, full_steps, type_ids_all, is_np_all, links_df, y_tr, folds, outer_val_fold=None)

    # Build 5 genuinely right-censored 305-feature slices at step <= 100, 201, 302, 403, 503!
    cens_X_base_list, cens_orig_rids, cens_y_list, cens_f_list, cens_has_dn = [], [], [], [], []
    fold_ends = [100, 201, 302, 403, 503]

    for f, end_s in enumerate(fold_ends):
        sub_mask = train_pd['step'].values <= end_s
        orig_rids = np.flatnonzero(sub_mask)
        sub_df = train_pd.loc[sub_mask, ['step', 'type', 'amount', 'nameOrig', 'nameDest']].reset_index(drop=True)
        X_v2_sub, _ = build_forensic_features_v2(sub_df, verbose=False)
        X_v4_sub, links_sub = compute_v3_v4_addons(sub_df, X_v2_sub, verbose=False)

        tail_local = (sub_df['step'].values >= (end_s - 30)) & (sub_df['type'].isin(CANDIDATE_TYPES).values)
        cens_X_base_list.append(X_v4_sub.loc[tail_local].to_numpy().astype(np.float32))
        cens_orig_rids.append(orig_rids[tail_local])
        cens_y_list.append(y_tr[orig_rids[tail_local]])
        cens_f_list.append(np.full(tail_local.sum(), f, dtype=np.int32))
        cens_has_dn.append((links_sub['link_fwd'].values[tail_local] >= 0))
        print(f"  Built v4 censored slice {f} (end={end_s}): rows={tail_local.sum()}, pos={cens_y_list[-1].sum()}", flush=True)

    X_cens_base = np.vstack(cens_X_base_list)
    rids_cens = np.concatenate(cens_orig_rids)
    y_cens = np.concatenate(cens_y_list)
    f_cens = np.concatenate(cens_f_list)
    has_dn_cens = np.concatenate(cens_has_dn)

    def attach_cens_rep(rep_source: np.ndarray) -> np.ndarray:
        rc = rep_source[rids_cens].copy()
        # Where forward link is censored in the truncated slice, mask downstream rep & forward seam!
        no_dn = ~has_dn_cens
        rc[no_dn, 16] = -1.0
        rc[no_dn, 17] = -1.0
        rc[no_dn, 19] = -1.0
        rc[no_dn, 20] = np.where(rc[no_dn, 18] >= 0, rc[no_dn, 18], -1.0)
        return np.hstack([X_cens_base, rc])

    # Validate on Fold 4 genuinely right-censored tail (`f_cens == 4`, steps 473..503 truncated at 503!)
    X_cens_f4mode = attach_cens_rep(rep_f4)
    va_tail_X = X_cens_f4mode[f_cens == 4]
    va_tail_y = y_cens[f_cens == 4]

    tr_base_m = (folds != 4) & cand_tr
    X_uncens_tr4 = np.hstack([X_base[:n_tr][tr_base_m], rep_f4[:n_tr][tr_base_m]])
    y_uncens_tr4 = y_tr[tr_base_m]

    tr_cens_X4 = np.vstack([X_uncens_tr4, X_cens_f4mode[f_cens != 4]])
    tr_cens_y4 = np.concatenate([y_uncens_tr4, y_cens[f_cens != 4]])
    tr_cens_w4 = np.concatenate([
        np.ones(len(y_uncens_tr4), dtype=np.float32),
        np.full((f_cens != 4).sum(), 4.5, dtype=np.float32)
    ])

    lgb_p = {
        'objective': 'binary', 'metric': 'binary_logloss', 'learning_rate': 0.025,
        'num_leaves': 63, 'min_child_samples': 25, 'subsample': 0.85, 'subsample_freq': 1,
        'colsample_bytree': 0.72, 'reg_alpha': 0.7, 'reg_lambda': 3.0, 'n_jobs': -1,
        'random_state': 42, 'verbose': -1,
    }

    bst_uncens = lgb.train(lgb_p, lgb.Dataset(X_uncens_tr4, label=y_uncens_tr4), num_boost_round=850)
    p_uncens_va = bst_uncens.predict(va_tail_X)

    bst_cens_lgb = lgb.train(lgb_p, lgb.Dataset(tr_cens_X4, label=tr_cens_y4, weight=tr_cens_w4), num_boost_round=850)
    p_cens_lgb_va = bst_cens_lgb.predict(va_tail_X)

    cb_cens = CatBoostClassifier(
        iterations=1400, learning_rate=0.035, depth=7, l2_leaf_reg=5.5,
        loss_function='Logloss', task_type='GPU', random_seed=42, verbose=False
    )
    cb_cens.fit(tr_cens_X4, tr_cens_y4, sample_weight=tr_cens_w4, verbose=False)
    p_cens_cat_va = cb_cens.predict_proba(va_tail_X)[:, 1]
    p_cens_ens_va = 0.50 * p_cens_lgb_va + 0.50 * p_cens_cat_va

    print("\n=== V4 RIGHT-HORIZON CENSORED VALIDATION (Fold 4 Truncated at step=503) ===", flush=True)
    print(f"  Uncensored v4 LGB      : PR={average_precision_score(va_tail_y, p_uncens_va):.8f} | ROC={roc_auc_score(va_tail_y, p_uncens_va):.10f} | LL={log_loss(va_tail_y, p_uncens_va):.6f}")
    print(f"  Censored v4 LGB        : PR={average_precision_score(va_tail_y, p_cens_lgb_va):.8f} | ROC={roc_auc_score(va_tail_y, p_cens_lgb_va):.10f} | LL={log_loss(va_tail_y, p_cens_lgb_va):.6f}")
    print(f"  Censored v4 CatBoost   : PR={average_precision_score(va_tail_y, p_cens_cat_va):.8f} | ROC={roc_auc_score(va_tail_y, p_cens_cat_va):.10f} | LL={log_loss(va_tail_y, p_cens_cat_va):.6f}")
    print(f"  Censored v4 LGB+Cat Ens: PR={average_precision_score(va_tail_y, p_cens_ens_va):.8f} | ROC={roc_auc_score(va_tail_y, p_cens_ens_va):.10f} | LL={log_loss(va_tail_y, p_cens_ens_va):.6f}", flush=True)

    # Full 5-Fold + 5-Slice Retrain for Test Right-Horizon Tail!
    X_cens_fullmode = attach_cens_rep(rep_full)
    X_uncens_full = np.hstack([X_base[:n_tr][cand_tr], rep_full[:n_tr][cand_tr]])
    full_tr_X = np.vstack([X_uncens_full, X_cens_fullmode])
    full_tr_y = np.concatenate([y_tr[cand_tr], y_cens])
    full_tr_w = np.concatenate([
        np.ones(cand_tr.sum(), dtype=np.float32),
        np.full(len(y_cens), 4.5, dtype=np.float32)
    ])

    X_te_cand = np.hstack([X_base[n_tr:][cand_te], rep_full[n_tr:][cand_te]])
    te_tail_lgb = np.zeros(n_te, dtype=np.float64)
    te_tail_cat = np.zeros(n_te, dtype=np.float64)

    for sd in [42, 142]:
        bl = lgb.train({**lgb_p, 'random_state': sd}, lgb.Dataset(full_tr_X, label=full_tr_y, weight=full_tr_w), num_boost_round=900)
        te_tail_lgb[cand_te] += bl.predict(X_te_cand) / 2.0

        bc = CatBoostClassifier(
            iterations=1500, learning_rate=0.035, depth=7, l2_leaf_reg=5.5,
            loss_function='Logloss', task_type='GPU', random_seed=sd, verbose=False
        )
        bc.fit(full_tr_X, full_tr_y, sample_weight=full_tr_w, verbose=False)
        te_tail_cat[cand_te] += bc.predict_proba(X_te_cand)[:, 1] / 2.0

    te_tail_v4 = 0.50 * te_tail_lgb + 0.50 * te_tail_cat
    np.save(f"{OUT_DIR}/test_tail_censored_v4.npy", te_tail_v4)
    print(f"Saved models/test_tail_censored_v4.npy in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
