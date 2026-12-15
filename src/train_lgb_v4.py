import os
import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from scipy.special import logit, expit
from sklearn.metrics import average_precision_score, roc_auc_score
from validation import assign_time_folds, evaluate_predictions, CANDIDATE_TYPES, N_FOLDS
from reputation_v4 import compute_nested_reputation_v4

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"


def unweight_spw(p: np.ndarray, spw: float) -> np.ndarray:
    return expit(logit(np.clip(p, 1e-7, 1.0 - 1e-7)) - np.log(spw))


def main():
    t0 = time.time()
    train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    n_tr = len(train_pd)
    n_te = len(test_pd)

    full_origs = np.concatenate([train_pd['nameOrig'].values, test_pd['nameOrig'].values]).astype(np.int64)
    full_dests = np.concatenate([train_pd['nameDest'].values, test_pd['nameDest'].values]).astype(np.int64)
    full_steps = np.concatenate([train_pd['step'].values, test_pd['step'].values]).astype(np.int64)

    X_base = pl.read_parquet(f"{DATA_DIR}/features_v4_base.parquet").to_numpy().astype(np.float32)
    base_cols = pl.read_parquet(f"{DATA_DIR}/features_v4_base.parquet", n_rows=1).columns
    links_df = pl.read_parquet(f"{DATA_DIR}/graph_links_v4.parquet").to_pandas()

    type_ids_all = X_base[:, base_cols.index('type_id')].astype(np.int8)
    is_np_all = X_base[:, base_cols.index('is_new_pair_24h')].astype(np.int32)

    folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
    cand_tr = train_pd['type'].isin(CANDIDATE_TYPES).values
    cand_te = test_pd['type'].isin(CANDIDATE_TYPES).values
    y_tr = train_pd['isFraud'].values

    fold_rep = {
        f: compute_nested_reputation_v4(full_origs, full_dests, full_steps, type_ids_all, is_np_all, links_df, y_tr, folds, outer_val_fold=f)
        for f in range(N_FOLDS)
    }
    full_rep = compute_nested_reputation_v4(full_origs, full_dests, full_steps, type_ids_all, is_np_all, links_df, y_tr, folds, outer_val_fold=None)

    def get_X(rep_mat, mask_bool, is_test=False):
        if not is_test:
            return np.hstack([X_base[:n_tr][mask_bool], rep_mat[:n_tr][mask_bool]])
        else:
            return np.hstack([X_base[n_tr:][mask_bool], rep_mat[n_tr:][mask_bool]])

    uni_params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'learning_rate': 0.025,
        'num_leaves': 63,
        'min_child_samples': 25,
        'subsample': 0.85,
        'subsample_freq': 1,
        'colsample_bytree': 0.70,
        'reg_alpha': 0.7,
        'reg_lambda': 3.0,
        'n_jobs': 6,
        'random_state': 42,
        'verbose': -1,
    }

    # 1. lgb_v4_uni
    print("\n--- Training lgb_v4_uni (305 Features) ---", flush=True)
    oof_uni = np.zeros(n_tr, dtype=np.float64)
    te_uni_cv = np.zeros(n_te, dtype=np.float64)
    iters_uni = []
    for f in range(N_FOLDS):
        tr_m = (folds != f) & cand_tr
        va_m = (folds == f) & cand_tr
        X_tr_f, X_va_f, X_te_f = get_X(fold_rep[f], tr_m, False), get_X(fold_rep[f], va_m, False), get_X(fold_rep[f], cand_te, True)
        dtr = lgb.Dataset(X_tr_f, label=y_tr[tr_m])
        dva = lgb.Dataset(X_va_f, label=y_tr[va_m], reference=dtr)
        bst = lgb.train(uni_params, dtr, num_boost_round=2500, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
        iters_uni.append(bst.best_iteration)
        oof_uni[va_m] = bst.predict(X_va_f, num_iteration=bst.best_iteration)
        te_uni_cv[cand_te] += bst.predict(X_te_f, num_iteration=bst.best_iteration) / N_FOLDS
        fm = folds == f
        print(f"  Fold {f}: iter={bst.best_iteration:4d} | PR={average_precision_score(y_tr[fm], oof_uni[fm]):.8f} | ROC={roc_auc_score(y_tr[fm], oof_uni[fm]):.10f}", flush=True)

    X_full_tr = get_X(full_rep, cand_tr, False)
    X_full_te = get_X(full_rep, cand_te, True)
    te_uni_ft = np.zeros(n_te, dtype=np.float64)
    for sd in [111, 222]:
        bf = lgb.train({**uni_params, 'random_state': sd}, lgb.Dataset(X_full_tr, label=y_tr[cand_tr]), num_boost_round=int(np.mean(iters_uni) * 1.12))
        te_uni_ft[cand_te] += bf.predict(X_full_te) / 2.0
    te_uni = 0.50 * te_uni_cv + 0.50 * te_uni_ft
    evaluate_predictions(train_pd, oof_uni, folds, label="lgb_v4_uni (305 Features + LOEO + Hung)")
    np.save(f"{OUT_DIR}/oof_lgb_v4_uni.npy", oof_uni)
    np.save(f"{OUT_DIR}/test_lgb_v4_uni.npy", te_uni)

    # 2. lgb_v4_spw (moderate spw=6.0 so leaves don't over-prune on rare solo ATOs!)
    print("\n--- Training lgb_v4_spw (spw=6.0) ---", flush=True)
    spw = 6.0
    spw_params = {**uni_params, 'scale_pos_weight': spw, 'num_leaves': 79, 'min_child_samples': 20, 'reg_alpha': 1.0, 'reg_lambda': 4.0, 'random_state': 333}
    oof_spw = np.zeros(n_tr, dtype=np.float64)
    te_spw_cv = np.zeros(n_te, dtype=np.float64)
    iters_spw = []
    for f in range(N_FOLDS):
        tr_m = (folds != f) & cand_tr
        va_m = (folds == f) & cand_tr
        X_tr_f, X_va_f, X_te_f = get_X(fold_rep[f], tr_m, False), get_X(fold_rep[f], va_m, False), get_X(fold_rep[f], cand_te, True)
        dtr = lgb.Dataset(X_tr_f, label=y_tr[tr_m])
        dva = lgb.Dataset(X_va_f, label=y_tr[va_m], reference=dtr)
        bst = lgb.train(spw_params, dtr, num_boost_round=2500, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
        iters_spw.append(bst.best_iteration)
        oof_spw[va_m] = unweight_spw(bst.predict(X_va_f, num_iteration=bst.best_iteration), spw)
        te_spw_cv[cand_te] += unweight_spw(bst.predict(X_te_f, num_iteration=bst.best_iteration), spw) / N_FOLDS
        fm = folds == f
        print(f"  Fold {f}: iter={bst.best_iteration:4d} | PR={average_precision_score(y_tr[fm], oof_spw[fm]):.8f} | ROC={roc_auc_score(y_tr[fm], oof_spw[fm]):.10f}", flush=True)

    te_spw_ft = np.zeros(n_te, dtype=np.float64)
    for sd in [341, 342]:
        bf = lgb.train({**spw_params, 'random_state': sd}, lgb.Dataset(X_full_tr, label=y_tr[cand_tr]), num_boost_round=int(np.mean(iters_spw) * 1.12))
        te_spw_ft[cand_te] += unweight_spw(bf.predict(X_full_te), spw) / 2.0
    te_spw = 0.50 * te_spw_cv + 0.50 * te_spw_ft
    evaluate_predictions(train_pd, oof_spw, folds, label="lgb_v4_spw (Bayes-Calibrated Tail Recall)")
    np.save(f"{OUT_DIR}/oof_lgb_v4_spw.npy", oof_spw)
    np.save(f"{OUT_DIR}/test_lgb_v4_spw.npy", te_spw)

    # 3. lgb_v4_spec (Per-Type Specialist)
    print("\n--- Training lgb_v4_spec (Per-Type Specialists) ---", flush=True)
    oof_spec = np.zeros(n_tr, dtype=np.float64)
    te_spec_cv = np.zeros(n_te, dtype=np.float64)
    te_spec_ft = np.zeros(n_te, dtype=np.float64)

    for t_name, nleaves in [('PAYMENT', 31), ('TRANSFER', 63), ('CASH_OUT', 63)]:
        t_tr_m = (train_pd['type'].values == t_name)
        t_te_m = (test_pd['type'].values == t_name)
        p_t = {**uni_params, 'num_leaves': nleaves, 'min_child_samples': 20, 'random_state': 555}
        b_iters = []
        for f in range(N_FOLDS):
            tr_m = (folds != f) & t_tr_m
            va_m = (folds == f) & t_tr_m
            X_tr_f, X_va_f, X_te_f = get_X(fold_rep[f], tr_m, False), get_X(fold_rep[f], va_m, False), get_X(fold_rep[f], t_te_m, True)
            dtr = lgb.Dataset(X_tr_f, label=y_tr[tr_m])
            dva = lgb.Dataset(X_va_f, label=y_tr[va_m], reference=dtr)
            bst = lgb.train(p_t, dtr, num_boost_round=2500, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
            b_iters.append(bst.best_iteration)
            oof_spec[va_m] = bst.predict(X_va_f, num_iteration=bst.best_iteration)
            te_spec_cv[t_te_m] += bst.predict(X_te_f, num_iteration=bst.best_iteration) / N_FOLDS

        X_ft_tr = get_X(full_rep, t_tr_m, False)
        X_ft_te = get_X(full_rep, t_te_m, True)
        for sd in [611, 612]:
            bf = lgb.train({**p_t, 'random_state': sd}, lgb.Dataset(X_ft_tr, label=y_tr[t_tr_m]), num_boost_round=int(np.mean(b_iters) * 1.12))
            te_spec_ft[t_te_m] += bf.predict(X_ft_te) / 2.0
        print(f"  LGB v4 Specialist {t_name:8s}: OOF PR={average_precision_score(y_tr[t_tr_m], oof_spec[t_tr_m]):.8f} | ROC={roc_auc_score(y_tr[t_tr_m], oof_spec[t_tr_m]):.10f}", flush=True)

    te_spec = 0.50 * te_spec_cv + 0.50 * te_spec_ft
    evaluate_predictions(train_pd, oof_spec, folds, label="lgb_v4_spec (Per-Type 305 Features)")
    np.save(f"{OUT_DIR}/oof_lgb_v4_spec.npy", oof_spec)
    np.save(f"{OUT_DIR}/test_lgb_v4_spec.npy", te_spec)
    print(f"Finished all v4 LightGBM models in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
