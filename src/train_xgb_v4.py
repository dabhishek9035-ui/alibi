import os
import time
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
from validation import assign_time_folds, evaluate_predictions, CANDIDATE_TYPES, N_FOLDS
from reputation_v4 import compute_nested_reputation_v4

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"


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
    y_tr = train_pd['isFraud'].values.astype(np.float32)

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

    xgb_base_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'tree_method': 'hist',
        'nthread': 8,
        'learning_rate': 0.03,
        'max_depth': 7,
        'min_child_weight': 4.0,
        'subsample': 0.85,
        'colsample_bytree': 0.72,
        'colsample_bylevel': 0.80,
        'reg_alpha': 0.8,
        'reg_lambda': 3.5,
        'max_bin': 512,
        'seed': 2026,
    }

    # 1. xgb_v4_spec (Per-Type Depth-6/7 Specialists + 100%-Train Retrain!)
    print("\n--- Training xgb_v4_spec (Per-Type Hist Depth 6/7, 305 Features) ---", flush=True)
    oof_spec = np.zeros(n_tr, dtype=np.float64)
    te_spec_cv = np.zeros(n_te, dtype=np.float64)
    te_spec_ft = np.zeros(n_te, dtype=np.float64)

    spec_cfgs = {
        'PAYMENT':  {'max_depth': 6, 'min_child_weight': 3.0, 'colsample_bytree': 0.75},
        'TRANSFER': {'max_depth': 7, 'min_child_weight': 4.0, 'colsample_bytree': 0.70},
        'CASH_OUT': {'max_depth': 7, 'min_child_weight': 4.0, 'colsample_bytree': 0.70},
    }

    for t_name, cfg in spec_cfgs.items():
        t_tr_m = (train_pd['type'].values == t_name)
        t_te_m = (test_pd['type'].values == t_name)
        p = {**xgb_base_params, **cfg}
        b_iters = []
        for f in range(N_FOLDS):
            tr_m = (folds != f) & t_tr_m
            va_m = (folds == f) & t_tr_m
            X_tr_f, X_va_f, X_te_f = get_X(fold_rep[f], tr_m, False), get_X(fold_rep[f], va_m, False), get_X(fold_rep[f], t_te_m, True)
            dtr = xgb.DMatrix(X_tr_f, label=y_tr[tr_m])
            dva = xgb.DMatrix(X_va_f, label=y_tr[va_m])
            dte = xgb.DMatrix(X_te_f)
            bst = xgb.train(p, dtr, num_boost_round=2200, evals=[(dva, 'val')], early_stopping_rounds=90, verbose_eval=False)
            b_iters.append(bst.best_iteration + 1)
            oof_spec[va_m] = bst.predict(dva, iteration_range=(0, bst.best_iteration + 1))
            te_spec_cv[t_te_m] += bst.predict(dte, iteration_range=(0, bst.best_iteration + 1)) / N_FOLDS

        f_iter = max(int(np.mean(b_iters) * 1.12), 250)
        d_ft_tr = xgb.DMatrix(get_X(full_rep, t_tr_m, False), label=y_tr[t_tr_m])
        d_ft_te = xgb.DMatrix(get_X(full_rep, t_te_m, True))
        for sd in [2101, 2102]:
            bf = xgb.train({**p, 'seed': sd}, d_ft_tr, num_boost_round=f_iter)
            te_spec_ft[t_te_m] += bf.predict(d_ft_te) / 2.0
        print(f"  XGB v4 Specialist {t_name:8s}: OOF PR={average_precision_score(y_tr[t_tr_m], oof_spec[t_tr_m]):.8f} | ROC={roc_auc_score(y_tr[t_tr_m], oof_spec[t_tr_m]):.10f}", flush=True)

    te_spec = 0.50 * te_spec_cv + 0.50 * te_spec_ft
    evaluate_predictions(train_pd, oof_spec, folds, label="xgb_v4_spec (Per-Type Hist 305 Features)")
    np.save(f"{OUT_DIR}/oof_xgb_v4_spec.npy", oof_spec)
    np.save(f"{OUT_DIR}/test_xgb_v4_spec.npy", te_spec)

    # 2. xgb_v4_uni (Unified Depth-7 + 100%-Train Retrain)
    print("\n--- Training xgb_v4_uni (Unified Hist Depth 7) ---", flush=True)
    oof_uni = np.zeros(n_tr, dtype=np.float64)
    te_uni_cv = np.zeros(n_te, dtype=np.float64)
    b_iters_u = []
    for f in range(N_FOLDS):
        tr_m = (folds != f) & cand_tr
        va_m = (folds == f) & cand_tr
        X_tr_f, X_va_f, X_te_f = get_X(fold_rep[f], tr_m, False), get_X(fold_rep[f], va_m, False), get_X(fold_rep[f], cand_te, True)
        dtr = xgb.DMatrix(X_tr_f, label=y_tr[tr_m])
        dva = xgb.DMatrix(X_va_f, label=y_tr[va_m])
        dte = xgb.DMatrix(X_te_f)
        bst = xgb.train(xgb_base_params, dtr, num_boost_round=2200, evals=[(dva, 'val')], early_stopping_rounds=90, verbose_eval=False)
        b_iters_u.append(bst.best_iteration + 1)
        oof_uni[va_m] = bst.predict(dva, iteration_range=(0, bst.best_iteration + 1))
        te_uni_cv[cand_te] += bst.predict(dte, iteration_range=(0, bst.best_iteration + 1)) / N_FOLDS
        fm = folds == f
        print(f"  Fold {f}: iter={bst.best_iteration:4d} | PR={average_precision_score(y_tr[fm], oof_uni[fm]):.8f} | ROC={roc_auc_score(y_tr[fm], oof_uni[fm]):.10f}", flush=True)

    f_iter_u = max(int(np.mean(b_iters_u) * 1.12), 250)
    d_ft_tr_u = xgb.DMatrix(get_X(full_rep, cand_tr, False), label=y_tr[cand_tr])
    d_ft_te_u = xgb.DMatrix(get_X(full_rep, cand_te, True))
    te_uni_ft = np.zeros(n_te, dtype=np.float64)
    for sd in [2201, 2202]:
        bf = xgb.train({**xgb_base_params, 'seed': sd}, d_ft_tr_u, num_boost_round=f_iter_u)
        te_uni_ft[cand_te] += bf.predict(d_ft_te_u) / 2.0

    te_uni = 0.50 * te_uni_cv + 0.50 * te_uni_ft
    evaluate_predictions(train_pd, oof_uni, folds, label="xgb_v4_uni (Unified Hist 305 Features)")
    np.save(f"{OUT_DIR}/oof_xgb_v4_uni.npy", oof_uni)
    np.save(f"{OUT_DIR}/test_xgb_v4_uni.npy", te_uni)
    print(f"Finished all v4 XGBoost models in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
