import argparse
import os
import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
import xgboost as xgb
import torch
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from validation import assign_time_folds, evaluate_predictions, CANDIDATE_TYPES, N_FOLDS
from reputation_v7 import compute_nested_reputation_v7
from train_v5_stage1 import fit_dual_scaler, apply_dual_scaler, train_nn_gpu_resident

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"


def _done(name: str) -> bool:
    return (
        os.path.exists(f"{OUT_DIR}/oof_{name}.npy")
        and os.path.exists(f"{OUT_DIR}/test_{name}.npy")
        and os.path.exists(f"{OUT_DIR}/test_folds_{name}.npy")
    )


def run_cpu_models(train_pd, test_pd, folds, cand_tr, cand_te, y_tr, X_base, fold_rep, full_rep):
    t0 = time.time()
    n_tr, n_te = len(train_pd), len(test_pd)

    def get_X(rep_mat, mask_bool, is_test=False):
        if not is_test:
            return np.hstack([X_base[:n_tr][mask_bool], rep_mat[:n_tr][mask_bool]])
        else:
            return np.hstack([X_base[n_tr:][mask_bool], rep_mat[n_tr:][mask_bool]])

    base_lgb = {
        'objective': 'binary', 'metric': 'binary_logloss', 'learning_rate': 0.025,
        'min_child_samples': 20, 'subsample': 0.85, 'subsample_freq': 1,
        'colsample_bytree': 0.70, 'reg_alpha': 0.7, 'reg_lambda': 3.0, 'n_jobs': 8,
        'verbose': -1,
    }

    # 1. lgb_v7_spec (2 seeds per fold averaged!)
    if _done("lgb_v7_spec"):
        print("\nSkipping lgb_v7_spec (already saved)", flush=True)
    else:
        print("\n--- Training lgb_v7_spec (372 Features, 2 seeds/fold) ---", flush=True)
        oof_spec = np.zeros(n_tr, dtype=np.float64)
        te_spec_folds = np.zeros((N_FOLDS, n_te), dtype=np.float64)
        te_spec_cv = np.zeros(n_te, dtype=np.float64)
        te_spec_ft = np.zeros(n_te, dtype=np.float64)
        for t_name, nleaves in [('PAYMENT', 31), ('TRANSFER', 63), ('CASH_OUT', 63)]:
            t_tr_m = (train_pd['type'].values == t_name)
            t_te_m = (test_pd['type'].values == t_name)
            b_iters = []
            for f in range(N_FOLDS):
                tr_m, va_m = (folds != f) & t_tr_m, (folds == f) & t_tr_m
                X_tr_f, X_va_f, X_te_f = get_X(fold_rep[f], tr_m, False), get_X(fold_rep[f], va_m, False), get_X(fold_rep[f], t_te_m, True)
                va_acc, te_acc = np.zeros(len(X_va_f)), np.zeros(len(X_te_f))
                for sd in [7110, 7120]:
                    p_t = {**base_lgb, 'num_leaves': nleaves, 'random_state': sd + f}
                    dtr = lgb.Dataset(X_tr_f, label=y_tr[tr_m])
                    dva = lgb.Dataset(X_va_f, label=y_tr[va_m], reference=dtr)
                    bst = lgb.train(p_t, dtr, num_boost_round=2500, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
                    b_iters.append(bst.best_iteration)
                    va_acc += bst.predict(X_va_f, num_iteration=bst.best_iteration) / 2.0
                    te_acc += bst.predict(X_te_f, num_iteration=bst.best_iteration) / 2.0
                oof_spec[va_m] = va_acc
                te_spec_folds[f, t_te_m] = te_acc
                te_spec_cv[t_te_m] += te_acc / N_FOLDS

            X_ft_tr, X_ft_te = get_X(full_rep, t_tr_m, False), get_X(full_rep, t_te_m, True)
            for sd in [7121, 7122]:
                bf = lgb.train({**base_lgb, 'num_leaves': nleaves, 'random_state': sd},
                               lgb.Dataset(X_ft_tr, label=y_tr[t_tr_m]),
                               num_boost_round=max(int(np.mean(b_iters) * 1.12), 150))
                te_spec_ft[t_te_m] += bf.predict(X_ft_te) / 2.0
            print(f"  LGB v7 Spec {t_name:8s}: PR={average_precision_score(y_tr[t_tr_m], oof_spec[t_tr_m]):.8f} | ROC={roc_auc_score(y_tr[t_tr_m], oof_spec[t_tr_m]):.10f}", flush=True)

        te_spec = 0.50 * te_spec_cv + 0.50 * te_spec_ft
        evaluate_predictions(train_pd, oof_spec, folds, label="lgb_v7_spec (372 Features)")
        np.save(f"{OUT_DIR}/oof_lgb_v7_spec.npy", oof_spec)
        np.save(f"{OUT_DIR}/test_lgb_v7_spec.npy", te_spec)
        np.save(f"{OUT_DIR}/test_folds_lgb_v7_spec.npy", te_spec_folds)

    # 2. lgb_v7_spw (Tail-Recall Per-Type)
    if _done("lgb_v7_spw"):
        print("\nSkipping lgb_v7_spw (already saved)", flush=True)
    else:
        print("\n--- Training lgb_v7_spw (Tail-Recall Per-Type, 372 Features) ---", flush=True)
        oof_spw = np.zeros(n_tr, dtype=np.float64)
        te_spw_folds = np.zeros((N_FOLDS, n_te), dtype=np.float64)
        te_spw_cv = np.zeros(n_te, dtype=np.float64)
        te_spw_ft = np.zeros(n_te, dtype=np.float64)
        for t_name, nleaves, spw in [('PAYMENT', 31, 3.0), ('TRANSFER', 63, 6.0), ('CASH_OUT', 63, 6.0)]:
            t_tr_m = (train_pd['type'].values == t_name)
            t_te_m = (test_pd['type'].values == t_name)
            p_t = {**base_lgb, 'num_leaves': nleaves, 'scale_pos_weight': spw, 'random_state': 7210}
            b_iters = []
            for f in range(N_FOLDS):
                tr_m, va_m = (folds != f) & t_tr_m, (folds == f) & t_tr_m
                X_tr_f, X_va_f, X_te_f = get_X(fold_rep[f], tr_m, False), get_X(fold_rep[f], va_m, False), get_X(fold_rep[f], t_te_m, True)
                dtr = lgb.Dataset(X_tr_f, label=y_tr[tr_m])
                dva = lgb.Dataset(X_va_f, label=y_tr[va_m], reference=dtr)
                bst = lgb.train(p_t, dtr, num_boost_round=2200, valid_sets=[dva], callbacks=[lgb.early_stopping(90, verbose=False)])
                b_iters.append(bst.best_iteration)
                oof_spw[va_m] = bst.predict(X_va_f, num_iteration=bst.best_iteration)
                p_te = bst.predict(X_te_f, num_iteration=bst.best_iteration)
                te_spw_folds[f, t_te_m] = p_te
                te_spw_cv[t_te_m] += p_te / N_FOLDS

            X_ft_tr, X_ft_te = get_X(full_rep, t_tr_m, False), get_X(full_rep, t_te_m, True)
            for sd in [7221, 7222]:
                bf = lgb.train({**p_t, 'random_state': sd}, lgb.Dataset(X_ft_tr, label=y_tr[t_tr_m]),
                               num_boost_round=max(int(np.mean(b_iters) * 1.12), 150))
                te_spw_ft[t_te_m] += bf.predict(X_ft_te) / 2.0
            print(f"  LGB v7 SPW  {t_name:8s}: PR={average_precision_score(y_tr[t_tr_m], oof_spw[t_tr_m]):.8f} | ROC={roc_auc_score(y_tr[t_tr_m], oof_spw[t_tr_m]):.10f}", flush=True)

        te_spw = 0.50 * te_spw_cv + 0.50 * te_spw_ft
        evaluate_predictions(train_pd, oof_spw, folds, label="lgb_v7_spw (Tail-Recall 372 Features)")
        np.save(f"{OUT_DIR}/oof_lgb_v7_spw.npy", oof_spw)
        np.save(f"{OUT_DIR}/test_lgb_v7_spw.npy", te_spw)
        np.save(f"{OUT_DIR}/test_folds_lgb_v7_spw.npy", te_spw_folds)

    # 3. xgb_v7_spec
    if _done("xgb_v7_spec"):
        print("\nSkipping xgb_v7_spec (already saved)", flush=True)
    else:
        print("\n--- Training xgb_v7_spec (372 Features, Hist CPU) ---", flush=True)
        xgb_p = {
            'objective': 'binary:logistic', 'eval_metric': 'logloss', 'tree_method': 'hist',
            'nthread': 8, 'learning_rate': 0.03, 'max_depth': 7, 'min_child_weight': 4.0,
            'subsample': 0.85, 'colsample_bytree': 0.72, 'colsample_bylevel': 0.80,
            'reg_alpha': 0.8, 'reg_lambda': 3.5, 'max_bin': 512, 'seed': 7300,
        }
        oof_xgb = np.zeros(n_tr, dtype=np.float64)
        te_xgb_folds = np.zeros((N_FOLDS, n_te), dtype=np.float64)
        te_xgb_cv = np.zeros(n_te, dtype=np.float64)
        te_xgb_ft = np.zeros(n_te, dtype=np.float64)
        spec_cfgs = {
            'PAYMENT':  {'max_depth': 6, 'min_child_weight': 3.0, 'colsample_bytree': 0.75},
            'TRANSFER': {'max_depth': 7, 'min_child_weight': 4.0, 'colsample_bytree': 0.70},
            'CASH_OUT': {'max_depth': 7, 'min_child_weight': 4.0, 'colsample_bytree': 0.70},
        }
        for t_name, cfg in spec_cfgs.items():
            t_tr_m = (train_pd['type'].values == t_name)
            t_te_m = (test_pd['type'].values == t_name)
            p = {**xgb_p, **cfg}
            b_iters = []
            for f in range(N_FOLDS):
                tr_m, va_m = (folds != f) & t_tr_m, (folds == f) & t_tr_m
                dtr = xgb.DMatrix(get_X(fold_rep[f], tr_m, False), label=y_tr[tr_m])
                dva = xgb.DMatrix(get_X(fold_rep[f], va_m, False), label=y_tr[va_m])
                dte = xgb.DMatrix(get_X(fold_rep[f], t_te_m, True))
                bst = xgb.train(p, dtr, num_boost_round=2200, evals=[(dva, 'val')], early_stopping_rounds=90, verbose_eval=False)
                b_iters.append(bst.best_iteration + 1)
                oof_xgb[va_m] = bst.predict(dva, iteration_range=(0, bst.best_iteration + 1))
                p_te = bst.predict(dte, iteration_range=(0, bst.best_iteration + 1))
                te_xgb_folds[f, t_te_m] = p_te
                te_xgb_cv[t_te_m] += p_te / N_FOLDS

            d_ft_tr = xgb.DMatrix(get_X(full_rep, t_tr_m, False), label=y_tr[t_tr_m])
            d_ft_te = xgb.DMatrix(get_X(full_rep, t_te_m, True))
            for sd in [7311, 7312]:
                bf = xgb.train({**p, 'seed': sd}, d_ft_tr, num_boost_round=max(int(np.mean(b_iters) * 1.12), 200))
                te_xgb_ft[t_te_m] += bf.predict(d_ft_te) / 2.0
            print(f"  XGB v7 Spec {t_name:8s}: PR={average_precision_score(y_tr[t_tr_m], oof_xgb[t_tr_m]):.8f} | ROC={roc_auc_score(y_tr[t_tr_m], oof_xgb[t_tr_m]):.10f}", flush=True)

        te_xgb = 0.50 * te_xgb_cv + 0.50 * te_xgb_ft
        evaluate_predictions(train_pd, oof_xgb, folds, label="xgb_v7_spec (372 Features)")
        np.save(f"{OUT_DIR}/oof_xgb_v7_spec.npy", oof_xgb)
        np.save(f"{OUT_DIR}/test_xgb_v7_spec.npy", te_xgb)
        np.save(f"{OUT_DIR}/test_folds_xgb_v7_spec.npy", te_xgb_folds)
    print(f"Finished CPU v7 Stage-1 models in {time.time() - t0:.1f}s!", flush=True)


def run_gpu_models(train_pd, test_pd, folds, cand_tr, cand_te, y_tr, X_base, oh_type, fold_rep, full_rep):
    t0 = time.time()
    n_tr, n_te = len(train_pd), len(test_pd)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def get_X(rep_mat, mask_bool, is_test=False):
        if not is_test:
            return np.hstack([X_base[:n_tr][mask_bool], rep_mat[:n_tr][mask_bool]])
        else:
            return np.hstack([X_base[n_tr:][mask_bool], rep_mat[n_tr:][mask_bool]])

    # 4. cat_v7_spec
    if _done("cat_v7_spec"):
        print("\nSkipping cat_v7_spec (already saved)", flush=True)
    else:
        print("\n--- Training cat_v7_spec (GPU Per-Type Specialists, 372 Features) ---", flush=True)
        oof_cat = np.zeros(n_tr, dtype=np.float64)
        te_cat_folds = np.zeros((N_FOLDS, n_te), dtype=np.float64)
        te_cat_cv = np.zeros(n_te, dtype=np.float64)
        te_cat_ft = np.zeros(n_te, dtype=np.float64)
        for t_name, dv in [('PAYMENT', 6), ('TRANSFER', 7), ('CASH_OUT', 7)]:
            t_tr_m = (train_pd['type'].values == t_name)
            t_te_m = (test_pd['type'].values == t_name)
            b_iters = []
            for f in range(N_FOLDS):
                tr_m, va_m = (folds != f) & t_tr_m, (folds == f) & t_tr_m
                X_tr_f, X_va_f, X_te_f = get_X(fold_rep[f], tr_m, False), get_X(fold_rep[f], va_m, False), get_X(fold_rep[f], t_te_m, True)
                cb = CatBoostClassifier(
                    iterations=3500, learning_rate=0.035, depth=dv, l2_leaf_reg=5.5,
                    random_strength=0.8, bagging_temperature=0.5, border_count=254,
                    loss_function='Logloss', eval_metric='Logloss', task_type='GPU',
                    random_seed=7400 + f, verbose=False,
                )
                cb.fit(X_tr_f, y_tr[tr_m], eval_set=(X_va_f, y_tr[va_m]), early_stopping_rounds=150, verbose=False)
                b_iters.append(cb.get_best_iteration())
                oof_cat[va_m] = cb.predict_proba(X_va_f)[:, 1]
                p_te = cb.predict_proba(X_te_f)[:, 1]
                te_cat_folds[f, t_te_m] = p_te
                te_cat_cv[t_te_m] += p_te / N_FOLDS

            X_ft_tr, X_ft_te = get_X(full_rep, t_tr_m, False), get_X(full_rep, t_te_m, True)
            f_iter = max(int(np.mean(b_iters) * 1.12), 400)
            for sd in [7411, 7412]:
                cb_f = CatBoostClassifier(
                    iterations=f_iter, learning_rate=0.035, depth=dv, l2_leaf_reg=5.5,
                    random_strength=0.8, bagging_temperature=0.5, border_count=254,
                    loss_function='Logloss', task_type='GPU', random_seed=sd, verbose=False,
                )
                cb_f.fit(X_ft_tr, y_tr[t_tr_m], verbose=False)
                te_cat_ft[t_te_m] += cb_f.predict_proba(X_ft_te)[:, 1] / 2.0
            print(f"  Cat v7 Spec {t_name:8s}: PR={average_precision_score(y_tr[t_tr_m], oof_cat[t_tr_m]):.8f} | ROC={roc_auc_score(y_tr[t_tr_m], oof_cat[t_tr_m]):.10f}", flush=True)

        te_cat = 0.50 * te_cat_cv + 0.50 * te_cat_ft
        evaluate_predictions(train_pd, oof_cat, folds, label="cat_v7_spec (GPU Per-Type 372 Features)")
        np.save(f"{OUT_DIR}/oof_cat_v7_spec.npy", oof_cat)
        np.save(f"{OUT_DIR}/test_cat_v7_spec.npy", te_cat)
        np.save(f"{OUT_DIR}/test_folds_cat_v7_spec.npy", te_cat_folds)

    # 5. cat_v7_uni (GPU Unified)
    if _done("cat_v7_uni"):
        print("\nSkipping cat_v7_uni (already saved)", flush=True)
    else:
        print("\n--- Training cat_v7_uni (GPU Unified depth=7, 372 Features) ---", flush=True)
        oof_cuni = np.zeros(n_tr, dtype=np.float64)
        te_cuni_folds = np.zeros((N_FOLDS, n_te), dtype=np.float64)
        te_cuni_cv = np.zeros(n_te, dtype=np.float64)
        b_iters = []
        for f in range(N_FOLDS):
            tr_m, va_m = (folds != f) & cand_tr, (folds == f) & cand_tr
            X_tr_f, X_va_f, X_te_f = get_X(fold_rep[f], tr_m, False), get_X(fold_rep[f], va_m, False), get_X(fold_rep[f], cand_te, True)
            cb = CatBoostClassifier(
                iterations=3500, learning_rate=0.035, depth=7, l2_leaf_reg=5.5,
                random_strength=0.8, bagging_temperature=0.5, border_count=254,
                loss_function='Logloss', eval_metric='Logloss', task_type='GPU',
                random_seed=7500 + f, verbose=False,
            )
            cb.fit(X_tr_f, y_tr[tr_m], eval_set=(X_va_f, y_tr[va_m]), early_stopping_rounds=150, verbose=False)
            b_iters.append(cb.get_best_iteration())
            oof_cuni[va_m] = cb.predict_proba(X_va_f)[:, 1]
            p_te = cb.predict_proba(X_te_f)[:, 1]
            te_cuni_folds[f, cand_te] = p_te
            te_cuni_cv[cand_te] += p_te / N_FOLDS
            fm = folds == f
            print(f"  CatUni Fold {f}: iter={cb.get_best_iteration():4d} | PR={average_precision_score(y_tr[fm], oof_cuni[fm]):.6f} | ROC={roc_auc_score(y_tr[fm], oof_cuni[fm]):.8f}", flush=True)

        X_ft_tr, X_ft_te = get_X(full_rep, cand_tr, False), get_X(full_rep, cand_te, True)
        f_iter = max(int(np.mean(b_iters) * 1.12), 500)
        te_cuni_ft = np.zeros(n_te, dtype=np.float64)
        for sd in [7511, 7512]:
            cb_f = CatBoostClassifier(
                iterations=f_iter, learning_rate=0.035, depth=7, l2_leaf_reg=5.5,
                random_strength=0.8, bagging_temperature=0.5, border_count=254,
                loss_function='Logloss', task_type='GPU', random_seed=sd, verbose=False,
            )
            cb_f.fit(X_ft_tr, y_tr[cand_tr], verbose=False)
            te_cuni_ft[cand_te] += cb_f.predict_proba(X_ft_te)[:, 1] / 2.0
        te_cuni = 0.50 * te_cuni_cv + 0.50 * te_cuni_ft
        evaluate_predictions(train_pd, oof_cuni, folds, label="cat_v7_uni (GPU Unified 372 Features)")
        np.save(f"{OUT_DIR}/oof_cat_v7_uni.npy", oof_cuni)
        np.save(f"{OUT_DIR}/test_cat_v7_uni.npy", te_cuni)
        np.save(f"{OUT_DIR}/test_folds_cat_v7_uni.npy", te_cuni_folds)

    # 6. cat_v7_spw (GPU Per-Type Tail-Recall)
    if _done("cat_v7_spw"):
        print("\nSkipping cat_v7_spw (already saved)", flush=True)
    else:
        print("\n--- Training cat_v7_spw (GPU Per-Type Tail-Recall depth=6, 372 Features) ---", flush=True)
        oof_cspw = np.zeros(n_tr, dtype=np.float64)
        te_cspw_folds = np.zeros((N_FOLDS, n_te), dtype=np.float64)
        te_cspw_cv = np.zeros(n_te, dtype=np.float64)
        te_cspw_ft = np.zeros(n_te, dtype=np.float64)
        for t_name, spw in [('PAYMENT', 3.0), ('TRANSFER', 6.0), ('CASH_OUT', 6.0)]:
            t_tr_m = (train_pd['type'].values == t_name)
            t_te_m = (test_pd['type'].values == t_name)
            b_iters = []
            for f in range(N_FOLDS):
                tr_m, va_m = (folds != f) & t_tr_m, (folds == f) & t_tr_m
                X_tr_f, X_va_f, X_te_f = get_X(fold_rep[f], tr_m, False), get_X(fold_rep[f], va_m, False), get_X(fold_rep[f], t_te_m, True)
                cb = CatBoostClassifier(
                    iterations=3000, learning_rate=0.035, depth=6, l2_leaf_reg=6.0,
                    scale_pos_weight=spw, loss_function='Logloss', eval_metric='Logloss',
                    task_type='GPU', random_seed=7600 + f, verbose=False,
                )
                cb.fit(X_tr_f, y_tr[tr_m], eval_set=(X_va_f, y_tr[va_m]), early_stopping_rounds=140, verbose=False)
                b_iters.append(cb.get_best_iteration())
                oof_cspw[va_m] = cb.predict_proba(X_va_f)[:, 1]
                p_te = cb.predict_proba(X_te_f)[:, 1]
                te_cspw_folds[f, t_te_m] = p_te
                te_cspw_cv[t_te_m] += p_te / N_FOLDS

            X_ft_tr, X_ft_te = get_X(full_rep, t_tr_m, False), get_X(full_rep, t_te_m, True)
            f_iter = max(int(np.mean(b_iters) * 1.12), 300)
            for sd in [7611, 7612]:
                cb_f = CatBoostClassifier(
                    iterations=f_iter, learning_rate=0.035, depth=6, l2_leaf_reg=6.0,
                    scale_pos_weight=spw, loss_function='Logloss',
                    task_type='GPU', random_seed=sd, verbose=False,
                )
                cb_f.fit(X_ft_tr, y_tr[t_tr_m], verbose=False)
                te_cspw_ft[t_te_m] += cb_f.predict_proba(X_ft_te)[:, 1] / 2.0
            print(f"  Cat v7 SPW  {t_name:8s}: PR={average_precision_score(y_tr[t_tr_m], oof_cspw[t_tr_m]):.8f} | ROC={roc_auc_score(y_tr[t_tr_m], oof_cspw[t_tr_m]):.10f}", flush=True)

        te_cspw = 0.50 * te_cspw_cv + 0.50 * te_cspw_ft
        evaluate_predictions(train_pd, oof_cspw, folds, label="cat_v7_spw (GPU Tail-Recall 372 Features)")
        np.save(f"{OUT_DIR}/oof_cat_v7_spw.npy", oof_cspw)
        np.save(f"{OUT_DIR}/test_cat_v7_spw.npy", te_cspw)
        np.save(f"{OUT_DIR}/test_folds_cat_v7_spw.npy", te_cspw_folds)

    # 7. nn_v7_cal (GPU-Resident DualStreamTabularNetV5)
    if _done("nn_v7_cal"):
        print("\nSkipping nn_v7_cal (already saved)", flush=True)
    else:
        print("\n--- Training nn_v7_cal (GPU-Resident DualStreamTabularNetV5, 375 Features) ---", flush=True)
        X_clean = np.nan_to_num(X_base, nan=0.0, posinf=1e5, neginf=-1e5)

        def get_nn_raw(rep_mat, mask_bool, is_test=False):
            if not is_test:
                return np.hstack([X_clean[:n_tr][mask_bool], rep_mat[:n_tr][mask_bool], oh_type[:n_tr][mask_bool]])
            else:
                return np.hstack([X_clean[n_tr:][mask_bool], rep_mat[n_tr:][mask_bool], oh_type[n_tr:][mask_bool]])

        y_f32 = y_tr.astype(np.float32)
        oof_nn = np.zeros(n_tr, dtype=np.float64)
        te_nn_folds = np.zeros((N_FOLDS, n_te), dtype=np.float64)
        te_nn_cv = np.zeros(n_te, dtype=np.float64)
        b_eps = []

        for f in range(N_FOLDS):
            ft0 = time.time()
            tr_m, va_m = (folds != f) & cand_tr, (folds == f) & cand_tr
            X_tr_s, scaler = fit_dual_scaler(get_nn_raw(fold_rep[f], tr_m, False), seed=7700 + f)
            X_va_s = apply_dual_scaler(get_nn_raw(fold_rep[f], va_m, False), scaler)
            X_te_s = apply_dual_scaler(get_nn_raw(fold_rep[f], cand_te, True), scaler)

            X_tr_g = torch.from_numpy(X_tr_s).to(device)
            y_tr_g = torch.from_numpy(y_f32[tr_m]).to(device)
            X_va_g = torch.from_numpy(X_va_s).to(device)
            y_va_g = torch.from_numpy(y_f32[va_m]).to(device)
            X_te_g = torch.from_numpy(X_te_s).to(device)

            vp, tp, bep = train_nn_gpu_resident(X_tr_g, y_tr_g, X_va_g, y_va_g, X_te_g, device, epochs=15, seed=7750 + f)
            oof_nn[va_m] = vp
            te_nn_folds[f, cand_te] = tp
            te_nn_cv[cand_te] += tp / N_FOLDS
            b_eps.append(bep)

            del X_tr_g, y_tr_g, X_va_g, y_va_g, X_te_g
            torch.cuda.empty_cache()
            fm = folds == f
            print(f"  NN v7 Fold {f} ({time.time()-ft0:.1f}s): ep={bep} | PR={average_precision_score(y_tr[fm], oof_nn[fm]):.6f} | ROC={roc_auc_score(y_tr[fm], oof_nn[fm]):.8f}", flush=True)

        X_ft_s, ft_scaler = fit_dual_scaler(get_nn_raw(full_rep, cand_tr, False), seed=7800)
        X_ft_te_s = apply_dual_scaler(get_nn_raw(full_rep, cand_te, True), ft_scaler)
        X_ft_g = torch.from_numpy(X_ft_s).to(device)
        y_ft_g = torch.from_numpy(y_f32[cand_tr]).to(device)
        X_ft_te_g = torch.from_numpy(X_ft_te_s).to(device)
        ep_ft = max(int(np.round(np.mean(b_eps))) + 1, 12)
        te_nn_ft = np.zeros(n_te, dtype=np.float64)
        for sd in [7811, 7812]:
            _, tpc, _ = train_nn_gpu_resident(X_ft_g, y_ft_g, None, None, X_ft_te_g, device, epochs=ep_ft, seed=sd)
            te_nn_ft[cand_te] += tpc / 2.0

        del X_ft_g, y_ft_g, X_ft_te_g
        torch.cuda.empty_cache()

        te_nn = 0.50 * te_nn_cv + 0.50 * te_nn_ft
        evaluate_predictions(train_pd, oof_nn, folds, label="nn_v7_cal (GPU DualStream 375 Features)")
        np.save(f"{OUT_DIR}/oof_nn_v7_cal.npy", oof_nn)
        np.save(f"{OUT_DIR}/test_nn_v7_cal.npy", te_nn)
        np.save(f"{OUT_DIR}/test_folds_nn_v7_cal.npy", te_nn_folds)
    print(f"Finished GPU v7 Stage-1 models in {time.time() - t0:.1f}s!", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['cpu', 'gpu', 'all'], default='all')
    args = parser.parse_args()

    train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    full_origs = np.concatenate([train_pd['nameOrig'].values, test_pd['nameOrig'].values]).astype(np.int64)
    full_dests = np.concatenate([train_pd['nameDest'].values, test_pd['nameDest'].values]).astype(np.int64)
    full_steps = np.concatenate([train_pd['step'].values, test_pd['step'].values]).astype(np.int64)

    X_df = pl.read_parquet(f"{DATA_DIR}/features_v7.parquet")
    base_cols = X_df.columns
    X_base = X_df.to_numpy().astype(np.float32)
    L7 = pl.read_parquet(f"{DATA_DIR}/graph_links_v7.parquet").to_pandas()

    type_ids_all = X_base[:, base_cols.index('type_id')].astype(np.int8)
    enp_all = X_base[:, base_cols.index('is_eff_new_pair')].astype(np.int32)
    clean_pair = (
        X_base[:, base_cols.index('orig_clean_tx_cnt')],
        X_base[:, base_cols.index('dest_clean_tx_cnt')],
    )
    oh_type = np.eye(5, dtype=np.float32)[type_ids_all][:, :3]

    folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
    cand_tr = train_pd['type'].isin(CANDIDATE_TYPES).values
    cand_te = test_pd['type'].isin(CANDIDATE_TYPES).values
    y_tr = train_pd['isFraud'].values.astype(np.int32)

    fold_rep = {
        f: compute_nested_reputation_v7(full_origs, full_dests, full_steps, type_ids_all, enp_all, clean_pair, L7, y_tr, folds, outer_val_fold=f)
        for f in range(N_FOLDS)
    }
    full_rep = compute_nested_reputation_v7(full_origs, full_dests, full_steps, type_ids_all, enp_all, clean_pair, L7, y_tr, folds, outer_val_fold=None)

    if args.mode in ('cpu', 'all'):
        run_cpu_models(train_pd, test_pd, folds, cand_tr, cand_te, y_tr, X_base, fold_rep, full_rep)
    if args.mode in ('gpu', 'all'):
        run_gpu_models(train_pd, test_pd, folds, cand_tr, cand_te, y_tr, X_base, oh_type, fold_rep, full_rep)


if __name__ == '__main__':
    main()
