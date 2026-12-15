import os
import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from validation import assign_time_folds, evaluate_predictions, CANDIDATE_TYPES, N_FOLDS

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"
os.makedirs(OUT_DIR, exist_ok=True)

t0 = time.time()
train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
n_train = len(train_pd)

X_all = pl.read_parquet(f"{DATA_DIR}/features_v1.parquet").to_pandas()
feat_cols = list(X_all.columns)
print(f"Loaded features_v1: {X_all.shape} in {time.time() - t0:.1f}s")

X_tr_full = X_all.iloc[:n_train]
X_te_full = X_all.iloc[n_train:]

folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
cand_mask = train_pd['type'].isin(CANDIDATE_TYPES).values
cand_te_mask = test_pd['type'].isin(CANDIDATE_TYPES).values
y_all = train_pd['isFraud'].values

oof_preds = np.zeros(n_train, dtype=np.float64)
test_preds = np.zeros(len(test_pd), dtype=np.float64)
importances = np.zeros(len(feat_cols), dtype=np.float64)

params = {
    'objective': 'binary',
    'metric': 'average_precision',
    'learning_rate': 0.03,
    'num_leaves': 63,
    'max_depth': -1,
    'min_child_samples': 25,
    'subsample': 0.85,
    'subsample_freq': 1,
    'colsample_bytree': 0.80,
    'reg_alpha': 0.5,
    'reg_lambda': 2.0,
    'n_estimators': 1500,
    'n_jobs': -1,
    'random_state': 42,
    'verbose': -1,
}

for f in range(N_FOLDS):
    f_t0 = time.time()
    tr_idx = (folds != f) & cand_mask
    va_idx = (folds == f) & cand_mask

    dtrain = lgb.Dataset(X_tr_full.loc[tr_idx], label=y_all[tr_idx])
    dval = lgb.Dataset(X_tr_full.loc[va_idx], label=y_all[va_idx], reference=dtrain)

    lgb_params = {k: v for k, v in params.items() if k != 'n_estimators'}
    booster = lgb.train(
        lgb_params,
        dtrain,
        num_boost_round=params['n_estimators'],
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(75, verbose=False)],
    )
    oof_preds[va_idx] = booster.predict(X_tr_full.loc[va_idx], num_iteration=booster.best_iteration)
    test_preds[cand_te_mask] += booster.predict(X_te_full.loc[cand_te_mask], num_iteration=booster.best_iteration) / N_FOLDS
    importances += booster.feature_importance(importance_type='gain') / N_FOLDS
    print(f"  Fold {f} finished at iter {booster.best_iteration} ({time.time() - f_t0:.1f}s)")

metrics = evaluate_predictions(train_pd, oof_preds, folds, label="v1_lgb_unified (139 Forensic Features)")

np.save(f"{OUT_DIR}/oof_lgb_v1.npy", oof_preds)
np.save(f"{OUT_DIR}/test_lgb_v1.npy", test_preds)

imp_df = pd.DataFrame({'feature': feat_cols, 'gain': importances}).sort_values('gain', ascending=False)
print("\n=== TOP 30 FEATURES BY GAIN ===")
print(imp_df.head(30).to_string(index=False))

# === SURGICAL ERROR ANALYSIS ===
diag = train_pd.copy()
diag['pred'] = oof_preds
diag['orig_tot'] = X_tr_full['orig_n_total'].values
diag['dest_tot'] = X_tr_full['dest_n_total'].values
diag['pair_span'] = X_tr_full['pair_undir_span'].values
diag['pair_cnt'] = X_tr_full['pair_undir_cnt'].values
diag['m1_fwd_r'] = X_tr_full['m1_fwd_ratio'].values
diag['m1_bwd_r'] = X_tr_full['m1_bwd_ratio'].values
diag['amt_med_r'] = X_tr_full['amt_to_clean_med'].values
diag['h_dist'] = X_tr_full['orig_hour_circ_dist'].values
diag['w6_pay'] = X_tr_full['w6_orig_pay'].values
diag['w12_ntr'] = X_tr_full['w12_orig_ntr'].values
diag['dest_mule'] = X_tr_full['dest_mule_pt_cnt'].values
diag['orig_mule'] = X_tr_full['orig_mule_pt_cnt'].values

print("\n=== TOP 25 FALSE POSITIVES (isFraud == 0, highest pred) ===")
fps = diag[diag['isFraud'] == 0].sort_values('pred', ascending=False).head(25)
print(fps[['step', 'type', 'amount', 'nameOrig', 'nameDest', 'pred', 'pair_cnt', 'pair_span',
           'orig_tot', 'dest_tot', 'm1_fwd_r', 'm1_bwd_r', 'amt_med_r', 'h_dist', 'w6_pay', 'w12_ntr', 'orig_mule', 'dest_mule']].to_string())

print("\n=== TOP 25 FALSE NEGATIVES (isFraud == 1, lowest pred) ===")
fns = diag[diag['isFraud'] == 1].sort_values('pred', ascending=True).head(25)
print(fns[['step', 'type', 'amount', 'nameOrig', 'nameDest', 'pred', 'pair_cnt', 'pair_span',
           'orig_tot', 'dest_tot', 'm1_fwd_r', 'm1_bwd_r', 'amt_med_r', 'h_dist', 'w6_pay', 'w12_ntr', 'orig_mule', 'dest_mule']].to_string())
