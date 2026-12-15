import os
import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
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
feat_cols = list(X_all.columns)
print(f"Loaded features_v2: {X_all.shape} in {time.time() - t0:.1f}s", flush=True)

X_tr_full = X_all.iloc[:n_train]
X_te_full = X_all.iloc[n_train:]

folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
cand_mask = train_pd['type'].isin(CANDIDATE_TYPES).values
cand_te_mask = test_pd['type'].isin(CANDIDATE_TYPES).values
y_all = train_pd['isFraud'].values

# =========================================================================
# 1. UNIFIED LIGHTGBM ON V2 FEATURES (early stopping on smooth binary_logloss!)
# =========================================================================
oof_uni = np.zeros(n_train, dtype=np.float64)
test_uni = np.zeros(len(test_pd), dtype=np.float64)
importances = np.zeros(len(feat_cols), dtype=np.float64)

lgb_params = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'learning_rate': 0.025,
    'num_leaves': 63,
    'max_depth': -1,
    'min_child_samples': 25,
    'subsample': 0.85,
    'subsample_freq': 1,
    'colsample_bytree': 0.75,
    'reg_alpha': 0.5,
    'reg_lambda': 2.5,
    'n_jobs': -1,
    'random_state': 42,
    'verbose': -1,
}

print("\n--- Training Model 1A: lgb_v2_unified ---", flush=True)
for f in range(N_FOLDS):
    f_t0 = time.time()
    tr_idx = (folds != f) & cand_mask
    va_idx = (folds == f) & cand_mask

    dtrain = lgb.Dataset(X_tr_full.loc[tr_idx], label=y_all[tr_idx])
    dval = lgb.Dataset(X_tr_full.loc[va_idx], label=y_all[va_idx], reference=dtrain)

    booster = lgb.train(
        lgb_params,
        dtrain,
        num_boost_round=2500,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    oof_uni[va_idx] = booster.predict(X_tr_full.loc[va_idx], num_iteration=booster.best_iteration)
    test_uni[cand_te_mask] += booster.predict(X_te_full.loc[cand_te_mask], num_iteration=booster.best_iteration) / N_FOLDS
    importances += booster.feature_importance(importance_type='gain') / N_FOLDS
    f_m = folds == f
    print(f"  Fold {f}: iter={booster.best_iteration:4d} | PR-AUC={average_precision_score(y_all[f_m], oof_uni[f_m]):.8f} | ROC-AUC={roc_auc_score(y_all[f_m], oof_uni[f_m]):.10f} ({time.time()-f_t0:.1f}s)", flush=True)

evaluate_predictions(train_pd, oof_uni, folds, label="v2_lgb_unified (204 Bilateral + LOO Features)")
np.save(f"{OUT_DIR}/oof_lgb_v2_uni.npy", oof_uni)
np.save(f"{OUT_DIR}/test_lgb_v2_uni.npy", test_uni)

# =========================================================================
# 2. TYPE-SPECIALIZED LIGHTGBM SUITE (Dedicated PAYMENT, TRANSFER, CASH_OUT models!)
# =========================================================================
oof_spec = np.zeros(n_train, dtype=np.float64)
test_spec = np.zeros(len(test_pd), dtype=np.float64)

spec_configs = {
    'PAYMENT':  {'num_leaves': 31, 'min_child_samples': 20, 'colsample_bytree': 0.75, 'reg_alpha': 0.5, 'reg_lambda': 2.0, 'learning_rate': 0.025},
    'TRANSFER': {'num_leaves': 63, 'min_child_samples': 20, 'colsample_bytree': 0.70, 'reg_alpha': 0.5, 'reg_lambda': 2.5, 'learning_rate': 0.025},
    'CASH_OUT': {'num_leaves': 63, 'min_child_samples': 20, 'colsample_bytree': 0.70, 'reg_alpha': 0.5, 'reg_lambda': 2.5, 'learning_rate': 0.025},
}

print("\n--- Training Model 1B: lgb_v2_specialist (Per-Type Models) ---", flush=True)
for t_name, cfg in spec_configs.items():
    t_mask_tr = (train_pd['type'].values == t_name)
    t_mask_te = (test_pd['type'].values == t_name)
    p = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'subsample': 0.85,
        'subsample_freq': 1,
        'n_jobs': -1,
        'random_state': 142,
        'verbose': -1,
        **cfg
    }
    for f in range(N_FOLDS):
        tr_idx = (folds != f) & t_mask_tr
        va_idx = (folds == f) & t_mask_tr
        dtrain = lgb.Dataset(X_tr_full.loc[tr_idx], label=y_all[tr_idx])
        dval = lgb.Dataset(X_tr_full.loc[va_idx], label=y_all[va_idx], reference=dtrain)
        booster = lgb.train(
            p, dtrain, num_boost_round=2500, valid_sets=[dval],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        oof_spec[va_idx] = booster.predict(X_tr_full.loc[va_idx], num_iteration=booster.best_iteration)
        test_spec[t_mask_te] += booster.predict(X_te_full.loc[t_mask_te], num_iteration=booster.best_iteration) / N_FOLDS
    print(f"  Finished specialist {t_name}: OOF PR-AUC = {average_precision_score(y_all[t_mask_tr], oof_spec[t_mask_tr]):.8f}", flush=True)

evaluate_predictions(train_pd, oof_spec, folds, label="v2_lgb_specialist (Per-Type Dedicated LGB)")
np.save(f"{OUT_DIR}/oof_lgb_v2_spec.npy", oof_spec)
np.save(f"{OUT_DIR}/test_lgb_v2_spec.npy", test_spec)

blend_lgb = 0.55 * oof_uni + 0.45 * oof_spec
evaluate_predictions(train_pd, blend_lgb, folds, label="Blend (0.55 Unified + 0.45 Specialist LGB)")

imp_df = pd.DataFrame({'feature': feat_cols, 'gain': importances}).sort_values('gain', ascending=False)
print("\n=== TOP 30 V2 FEATURES BY GAIN ===", flush=True)
print(imp_df.head(30).to_string(index=False), flush=True)

print("\n=== V2 ERROR SUMMARY (on Blend) ===", flush=True)
print("Positives (4797) with pred > 0.50:", (blend_lgb[y_all==1] > 0.50).sum())
print("Positives with pred < 0.05:", (blend_lgb[y_all==1] < 0.05).sum())
print("Positives with pred < 0.005:", (blend_lgb[y_all==1] < 0.005).sum())
print("Negatives with pred > 0.50:", (blend_lgb[y_all==0] > 0.50).sum())
print("Negatives with pred > 0.90:", (blend_lgb[y_all==0] > 0.90).sum())
