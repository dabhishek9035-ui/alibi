import os
import time
import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier
from scipy.special import logit, expit
from sklearn.metrics import average_precision_score, roc_auc_score
from validation import assign_time_folds, evaluate_predictions, CANDIDATE_TYPES, N_FOLDS
from reputation_v3 import compute_nested_reputation_for_fold

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"


def unweight_spw(p: np.ndarray, spw: float) -> np.ndarray:
    l = logit(np.clip(p, 1e-7, 1.0 - 1e-7)) - np.log(spw)
    return expit(l)


def main():
    t0 = time.time()
    train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    n_tr = len(train_pd)
    n_te = len(test_pd)

    full_origs = np.concatenate([train_pd['nameOrig'].values, test_pd['nameOrig'].values]).astype(np.int64)
    full_dests = np.concatenate([train_pd['nameDest'].values, test_pd['nameDest'].values]).astype(np.int64)

    X_base = pl.read_parquet(f"{DATA_DIR}/features_v3_base.parquet").to_numpy().astype(np.float32)
    base_cols = pl.read_parquet(f"{DATA_DIR}/features_v3_base.parquet", n_rows=1).columns
    links_df = pl.read_parquet(f"{DATA_DIR}/graph_links_v2.parquet").to_pandas()

    type_ids_all = X_base[:, base_cols.index('type_id')].astype(np.int8)
    is_np_all = X_base[:, base_cols.index('is_new_pair_24h')].astype(np.int32)

    folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
    cand_tr = train_pd['type'].isin(CANDIDATE_TYPES).values
    cand_te = test_pd['type'].isin(CANDIDATE_TYPES).values
    y_tr = train_pd['isFraud'].values.astype(np.int32)

    fold_rep = {}
    for f in range(N_FOLDS):
        fold_rep[f] = compute_nested_reputation_for_fold(
            full_origs, full_dests, type_ids_all, is_np_all, y_tr, folds, links_df, outer_val_fold=f
        )
    full_rep = compute_nested_reputation_for_fold(
        full_origs, full_dests, type_ids_all, is_np_all, y_tr, folds, links_df, outer_val_fold=None
    )

    def get_X(rep_mat, mask_bool, is_test=False):
        if not is_test:
            return np.hstack([X_base[:n_tr][mask_bool], rep_mat[:n_tr][mask_bool]])
        else:
            return np.hstack([X_base[n_tr:][mask_bool], rep_mat[n_tr:][mask_bool]])

    # =========================================================================
    # 1. cat_v3_uni (GPU Oblivious depth=7 + 100%-Train 2-Seed Retrain)
    # =========================================================================
    print("\n--- Training cat_v3_uni (GPU Oblivious depth=7) ---", flush=True)
    oof_uni = np.zeros(n_tr, dtype=np.float64)
    te_uni_cv = np.zeros(n_te, dtype=np.float64)
    b_iters_uni = []

    for f in range(N_FOLDS):
        tr_m = (folds != f) & cand_tr
        va_m = (folds == f) & cand_tr
        X_tr_f = get_X(fold_rep[f], tr_m, False)
        X_va_f = get_X(fold_rep[f], va_m, False)
        X_te_f = get_X(fold_rep[f], cand_te, True)

        cb = CatBoostClassifier(
            iterations=3500, learning_rate=0.035, depth=7, l2_leaf_reg=5.0,
            random_strength=0.8, bagging_temperature=0.5, border_count=254,
            loss_function='Logloss', eval_metric='Logloss', task_type='GPU',
            random_seed=800 + f, verbose=False,
        )
        cb.fit(X_tr_f, y_tr[tr_m], eval_set=(X_va_f, y_tr[va_m]), early_stopping_rounds=150, verbose=False)
        b_iters_uni.append(cb.get_best_iteration())
        oof_uni[va_m] = cb.predict_proba(X_va_f)[:, 1]
        te_uni_cv[cand_te] += cb.predict_proba(X_te_f)[:, 1] / N_FOLDS
        fm = folds == f
        print(f"  Fold {f}: iter={cb.get_best_iteration():4d} | PR-AUC={average_precision_score(y_tr[fm], oof_uni[fm]):.8f} | ROC-AUC={roc_auc_score(y_tr[fm], oof_uni[fm]):.10f}", flush=True)

    f_iter_uni = max(int(np.mean(b_iters_uni) * 1.12), 500)
    X_full_tr = get_X(full_rep, cand_tr, False)
    X_full_te = get_X(full_rep, cand_te, True)
    te_uni_full = np.zeros(n_te, dtype=np.float64)
    for sd in [811, 822]:
        cb_f = CatBoostClassifier(
            iterations=f_iter_uni, learning_rate=0.035, depth=7, l2_leaf_reg=5.0,
            random_strength=0.8, bagging_temperature=0.5, border_count=254,
            loss_function='Logloss', task_type='GPU', random_seed=sd, verbose=False,
        )
        cb_f.fit(X_full_tr, y_tr[cand_tr], verbose=False)
        te_uni_full[cand_te] += cb_f.predict_proba(X_full_te)[:, 1] / 2.0

    te_uni = 0.50 * te_uni_cv + 0.50 * te_uni_full
    evaluate_predictions(train_pd, oof_uni, folds, label="cat_v3_uni (GPU Oblivious + Nested Mule Rep)")
    np.save(f"{OUT_DIR}/oof_cat_v3_uni.npy", oof_uni)
    np.save(f"{OUT_DIR}/test_cat_v3_uni.npy", te_uni)

    # =========================================================================
    # 2. cat_v3_tail_spw (GPU Oblivious depth=8 + scale_pos_weight=12.0 Tail Recall!)
    # =========================================================================
    print("\n--- Training cat_v3_tail_spw (GPU Oblivious depth=8, spw=12.0) ---", flush=True)
    spw = 12.0
    oof_spw = np.zeros(n_tr, dtype=np.float64)
    te_spw_cv = np.zeros(n_te, dtype=np.float64)
    b_iters_spw = []

    for f in range(N_FOLDS):
        tr_m = (folds != f) & cand_tr
        va_m = (folds == f) & cand_tr
        X_tr_f = get_X(fold_rep[f], tr_m, False)
        X_va_f = get_X(fold_rep[f], va_m, False)
        X_te_f = get_X(fold_rep[f], cand_te, True)

        cb = CatBoostClassifier(
            iterations=3000, learning_rate=0.03, depth=8, l2_leaf_reg=8.0,
            scale_pos_weight=spw, random_strength=1.0, bagging_temperature=0.6,
            border_count=254, loss_function='Logloss', eval_metric='Logloss',
            task_type='GPU', random_seed=900 + f, verbose=False,
        )
        cb.fit(X_tr_f, y_tr[tr_m], eval_set=(X_va_f, y_tr[va_m]), early_stopping_rounds=150, verbose=False)
        b_iters_spw.append(cb.get_best_iteration())
        oof_spw[va_m] = unweight_spw(cb.predict_proba(X_va_f)[:, 1], spw)
        te_spw_cv[cand_te] += unweight_spw(cb.predict_proba(X_te_f)[:, 1], spw) / N_FOLDS
        fm = folds == f
        print(f"  Fold {f}: iter={cb.get_best_iteration():4d} | PR-AUC={average_precision_score(y_tr[fm], oof_spw[fm]):.8f} | ROC-AUC={roc_auc_score(y_tr[fm], oof_spw[fm]):.10f}", flush=True)

    f_iter_spw = max(int(np.mean(b_iters_spw) * 1.12), 500)
    te_spw_full = np.zeros(n_te, dtype=np.float64)
    for sd in [911, 922]:
        cb_f = CatBoostClassifier(
            iterations=f_iter_spw, learning_rate=0.03, depth=8, l2_leaf_reg=8.0,
            scale_pos_weight=spw, random_strength=1.0, bagging_temperature=0.6,
            border_count=254, loss_function='Logloss', task_type='GPU', random_seed=sd, verbose=False,
        )
        cb_f.fit(X_full_tr, y_tr[cand_tr], verbose=False)
        te_spw_full[cand_te] += unweight_spw(cb_f.predict_proba(X_full_te)[:, 1], spw) / 2.0

    te_spw = 0.50 * te_spw_cv + 0.50 * te_spw_full
    evaluate_predictions(train_pd, oof_spw, folds, label="cat_v3_tail_spw (GPU Depth-8 Tail Recall)")
    np.save(f"{OUT_DIR}/oof_cat_v3_spw.npy", oof_spw)
    np.save(f"{OUT_DIR}/test_cat_v3_spw.npy", te_spw)

    # =========================================================================
    # 3. cat_v3_spec (GPU Per-Type Specialists + 100%-Train Retrain)
    # =========================================================================
    print("\n--- Training cat_v3_spec (GPU Per-Type Specialists) ---", flush=True)
    oof_spec = np.zeros(n_tr, dtype=np.float64)
    te_spec_cv = np.zeros(n_te, dtype=np.float64)
    te_spec_full = np.zeros(n_te, dtype=np.float64)

    for t_name, dv in [('PAYMENT', 6), ('TRANSFER', 7), ('CASH_OUT', 7)]:
        t_tr_m = (train_pd['type'].values == t_name)
        t_te_m = (test_pd['type'].values == t_name)
        b_iters = []
        for f in range(N_FOLDS):
            tr_m = (folds != f) & t_tr_m
            va_m = (folds == f) & t_tr_m
            X_tr_f = get_X(fold_rep[f], tr_m, False)
            X_va_f = get_X(fold_rep[f], va_m, False)
            X_te_f = get_X(fold_rep[f], t_te_m, True)
            cb = CatBoostClassifier(
                iterations=3500, learning_rate=0.035, depth=dv, l2_leaf_reg=5.0,
                random_strength=0.8, bagging_temperature=0.5, border_count=254,
                loss_function='Logloss', eval_metric='Logloss', task_type='GPU',
                random_seed=950 + f, verbose=False,
            )
            cb.fit(X_tr_f, y_tr[tr_m], eval_set=(X_va_f, y_tr[va_m]), early_stopping_rounds=150, verbose=False)
            b_iters.append(cb.get_best_iteration())
            oof_spec[va_m] = cb.predict_proba(X_va_f)[:, 1]
            te_spec_cv[t_te_m] += cb.predict_proba(X_te_f)[:, 1] / N_FOLDS

        f_iter = max(int(np.mean(b_iters) * 1.12), 400)
        X_ft_tr = get_X(full_rep, t_tr_m, False)
        X_ft_te = get_X(full_rep, t_te_m, True)
        for sd in [961, 962]:
            cb_f = CatBoostClassifier(
                iterations=f_iter, learning_rate=0.035, depth=dv, l2_leaf_reg=5.0,
                random_strength=0.8, bagging_temperature=0.5, border_count=254,
                loss_function='Logloss', task_type='GPU', random_seed=sd, verbose=False,
            )
            cb_f.fit(X_ft_tr, y_tr[t_tr_m], verbose=False)
            te_spec_full[t_te_m] += cb_f.predict_proba(X_ft_te)[:, 1] / 2.0
        print(f"  CatBoost v3 Specialist {t_name:8s}: OOF PR-AUC={average_precision_score(y_tr[t_tr_m], oof_spec[t_tr_m]):.8f} | ROC-AUC={roc_auc_score(y_tr[t_tr_m], oof_spec[t_tr_m]):.10f}", flush=True)

    te_spec = 0.50 * te_spec_cv + 0.50 * te_spec_full
    evaluate_predictions(train_pd, oof_spec, folds, label="cat_v3_spec (GPU Per-Type + Nested Mule Rep)")
    np.save(f"{OUT_DIR}/oof_cat_v3_spec.npy", oof_spec)
    np.save(f"{OUT_DIR}/test_cat_v3_spec.npy", te_spec)
    print(f"Finished all v3 CatBoost GPU models in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
