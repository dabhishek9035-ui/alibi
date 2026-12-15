import os
import time
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
from validation import assign_time_folds, evaluate_predictions, CANDIDATE_TYPES, N_FOLDS

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"
os.makedirs(OUT_DIR, exist_ok=True)

t0 = time.time()
train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
n_train = len(train_pd)

X_all = pl.read_parquet(f"{DATA_DIR}/features_v2.parquet").to_pandas()
# Ensure all columns are float32 for ultra-fast GPU QuantileDMatrix
X_all_f32 = X_all.astype(np.float32)
X_tr_full = X_all_f32.iloc[:n_train]
X_te_full = X_all_f32.iloc[n_train:]

folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
cand_mask = train_pd['type'].isin(CANDIDATE_TYPES).values
cand_te_mask = test_pd['type'].isin(CANDIDATE_TYPES).values
y_all = train_pd['isFraud'].values.astype(np.float32)

# =========================================================================
# 1. UNIFIED XGBOOST GPU (Depth-wise Hist Trees, depth=7)
# =========================================================================
oof_xgb_uni = np.zeros(n_train, dtype=np.float64)
test_xgb_uni = np.zeros(len(test_pd), dtype=np.float64)

xgb_params = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'tree_method': 'hist',
    'device': 'cuda',
    'learning_rate': 0.025,
    'max_depth': 7,
    'min_child_weight': 5.0,
    'subsample': 0.85,
    'colsample_bytree': 0.75,
    'colsample_bylevel': 0.80,
    'reg_alpha': 0.8,
    'reg_lambda': 3.0,
    'max_bin': 512,
    'seed': 77,
}

print("\n--- Training Model 2A: xgb_v2_unified (CUDA) ---", flush=True)
dtest_cand = xgb.DMatrix(X_te_full.loc[cand_te_mask])

for f in range(N_FOLDS):
    f_t0 = time.time()
    tr_idx = (folds != f) & cand_mask
    va_idx = (folds == f) & cand_mask

    dtrain = xgb.DMatrix(X_tr_full.loc[tr_idx], label=y_all[tr_idx])
    dval = xgb.DMatrix(X_tr_full.loc[va_idx], label=y_all[va_idx])

    bst = xgb.train(
        xgb_params,
        dtrain,
        num_boost_round=2500,
        evals=[(dval, 'val')],
        early_stopping_rounds=100,
        verbose_eval=False,
    )
    oof_xgb_uni[va_idx] = bst.predict(dval, iteration_range=(0, bst.best_iteration + 1))
    test_xgb_uni[cand_te_mask] += bst.predict(dtest_cand, iteration_range=(0, bst.best_iteration + 1)) / N_FOLDS
    f_m = folds == f
    print(f"  Fold {f}: iter={bst.best_iteration:4d} | PR-AUC={average_precision_score(y_all[f_m], oof_xgb_uni[f_m]):.8f} | ROC-AUC={roc_auc_score(y_all[f_m], oof_xgb_uni[f_m]):.10f} ({time.time()-f_t0:.1f}s)", flush=True)

evaluate_predictions(train_pd, oof_xgb_uni, folds, label="v2_xgb_unified (CUDA Depth-7)")
np.save(f"{OUT_DIR}/oof_xgb_v2_uni.npy", oof_xgb_uni)
np.save(f"{OUT_DIR}/test_xgb_v2_uni.npy", test_xgb_uni)

# =========================================================================
# 2. TYPE-SPECIALIZED XGBOOST GPU (Per-Type Depth-6/7 Models)
# =========================================================================
oof_xgb_spec = np.zeros(n_train, dtype=np.float64)
test_xgb_spec = np.zeros(len(test_pd), dtype=np.float64)

spec_xgb_cfgs = {
    'PAYMENT':  {'max_depth': 6, 'min_child_weight': 3.0, 'colsample_bytree': 0.75, 'learning_rate': 0.025},
    'TRANSFER': {'max_depth': 7, 'min_child_weight': 4.0, 'colsample_bytree': 0.70, 'learning_rate': 0.025},
    'CASH_OUT': {'max_depth': 7, 'min_child_weight': 4.0, 'colsample_bytree': 0.70, 'learning_rate': 0.025},
}

print("\n--- Training Model 2B: xgb_v2_specialist (CUDA) ---", flush=True)
for t_name, cfg in spec_xgb_cfgs.items():
    t_mask_tr = (train_pd['type'].values == t_name)
    t_mask_te = (test_pd['type'].values == t_name)
    dte_t = xgb.DMatrix(X_te_full.loc[t_mask_te])
    p = {**xgb_params, **cfg, 'seed': 177}
    for f in range(N_FOLDS):
        tr_idx = (folds != f) & t_mask_tr
        va_idx = (folds == f) & t_mask_tr
        dtrain = xgb.DMatrix(X_tr_full.loc[tr_idx], label=y_all[tr_idx])
        dval = xgb.DMatrix(X_tr_full.loc[va_idx], label=y_all[va_idx])
        bst = xgb.train(p, dtrain, num_boost_round=2500, evals=[(dval, 'val')],
                        early_stopping_rounds=100, verbose_eval=False)
        oof_xgb_spec[va_idx] = bst.predict(dval, iteration_range=(0, bst.best_iteration + 1))
        test_xgb_spec[t_mask_te] += bst.predict(dte_t, iteration_range=(0, bst.best_iteration + 1)) / N_FOLDS
    print(f"  Finished XGB specialist {t_name}: OOF PR-AUC = {average_precision_score(y_all[t_mask_tr], oof_xgb_spec[t_mask_tr]):.8f}", flush=True)

evaluate_predictions(train_pd, oof_xgb_spec, folds, label="v2_xgb_specialist (CUDA Per-Type)")
np.save(f"{OUT_DIR}/oof_xgb_v2_spec.npy", oof_xgb_spec)
np.save(f"{OUT_DIR}/test_xgb_v2_spec.npy", test_xgb_spec)
print(f"Total XGBoost GPU elapsed: {time.time() - t0:.1f}s", flush=True)
