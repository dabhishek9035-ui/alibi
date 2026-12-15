import os
import time
import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score, roc_auc_score
from validation import assign_time_folds, evaluate_predictions, CANDIDATE_TYPES, N_FOLDS

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"
os.makedirs(OUT_DIR, exist_ok=True)

t0 = time.time()
train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
n_train = len(train_pd)

X_all = pl.read_parquet(f"{DATA_DIR}/features_v2.parquet").to_pandas().astype(np.float32)
X_tr_full = X_all.iloc[:n_train]
X_te_full = X_all.iloc[n_train:]

folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
cand_mask = train_pd['type'].isin(CANDIDATE_TYPES).values
cand_te_mask = test_pd['type'].isin(CANDIDATE_TYPES).values
y_all = train_pd['isFraud'].values.astype(np.int32)

# =========================================================================
# 1. UNIFIED CATBOOST GPU OBLIVIOUS TREES (depth=7)
# =========================================================================
oof_cat_uni = np.zeros(n_train, dtype=np.float64)
test_cat_uni = np.zeros(len(test_pd), dtype=np.float64)

print("\n--- Training Model 3A: cat_v2_unified (GPU Oblivious Trees depth=7) ---", flush=True)
X_te_cand = X_te_full.loc[cand_te_mask]

for f in range(N_FOLDS):
    f_t0 = time.time()
    tr_idx = (folds != f) & cand_mask
    va_idx = (folds == f) & cand_mask

    cb = CatBoostClassifier(
        iterations=3500,
        learning_rate=0.035,
        depth=7,
        l2_leaf_reg=5.0,
        random_strength=0.8,
        bagging_temperature=0.5,
        border_count=254,
        loss_function='Logloss',
        eval_metric='Logloss',
        task_type='GPU',
        random_seed=99 + f,
        verbose=False,
    )
    cb.fit(
        X_tr_full.loc[tr_idx], y_all[tr_idx],
        eval_set=(X_tr_full.loc[va_idx], y_all[va_idx]),
        early_stopping_rounds=150,
        verbose=False,
    )
    oof_cat_uni[va_idx] = cb.predict_proba(X_tr_full.loc[va_idx])[:, 1]
    test_cat_uni[cand_te_mask] += cb.predict_proba(X_te_cand)[:, 1] / N_FOLDS
    f_m = folds == f
    print(f"  Fold {f}: iter={cb.get_best_iteration():4d} | PR-AUC={average_precision_score(y_all[f_m], oof_cat_uni[f_m]):.8f} | ROC-AUC={roc_auc_score(y_all[f_m], oof_cat_uni[f_m]):.10f} ({time.time()-f_t0:.1f}s)", flush=True)

evaluate_predictions(train_pd, oof_cat_uni, folds, label="v2_cat_unified (GPU Oblivious Depth-7)")
np.save(f"{OUT_DIR}/oof_cat_v2_uni.npy", oof_cat_uni)
np.save(f"{OUT_DIR}/test_cat_v2_uni.npy", test_cat_uni)

# =========================================================================
# 2. TYPE-SPECIALIZED CATBOOST GPU OBLIVIOUS TREES
# =========================================================================
oof_cat_spec = np.zeros(n_train, dtype=np.float64)
test_cat_spec = np.zeros(len(test_pd), dtype=np.float64)

print("\n--- Training Model 3B: cat_v2_specialist (GPU Per-Type) ---", flush=True)
for t_name, depth_v in [('PAYMENT', 6), ('TRANSFER', 7), ('CASH_OUT', 7)]:
    t_mask_tr = (train_pd['type'].values == t_name)
    t_mask_te = (test_pd['type'].values == t_name)
    X_te_t = X_te_full.loc[t_mask_te]
    for f in range(N_FOLDS):
        tr_idx = (folds != f) & t_mask_tr
        va_idx = (folds == f) & t_mask_tr
        cb = CatBoostClassifier(
            iterations=3500,
            learning_rate=0.035,
            depth=depth_v,
            l2_leaf_reg=5.0,
            random_strength=0.8,
            bagging_temperature=0.5,
            border_count=254,
            loss_function='Logloss',
            eval_metric='Logloss',
            task_type='GPU',
            random_seed=299 + f,
            verbose=False,
        )
        cb.fit(
            X_tr_full.loc[tr_idx], y_all[tr_idx],
            eval_set=(X_tr_full.loc[va_idx], y_all[va_idx]),
            early_stopping_rounds=150,
            verbose=False,
        )
        oof_cat_spec[va_idx] = cb.predict_proba(X_tr_full.loc[va_idx])[:, 1]
        test_cat_spec[t_mask_te] += cb.predict_proba(X_te_t)[:, 1] / N_FOLDS
    print(f"  Finished CatBoost specialist {t_name}: OOF PR-AUC = {average_precision_score(y_all[t_mask_tr], oof_cat_spec[t_mask_tr]):.8f}", flush=True)

evaluate_predictions(train_pd, oof_cat_spec, folds, label="v2_cat_specialist (GPU Per-Type)")
np.save(f"{OUT_DIR}/oof_cat_v2_spec.npy", oof_cat_spec)
np.save(f"{OUT_DIR}/test_cat_v2_spec.npy", test_cat_spec)
print(f"Total CatBoost GPU elapsed: {time.time() - t0:.1f}s", flush=True)
