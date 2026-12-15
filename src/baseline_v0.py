import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from sklearn.metrics import average_precision_score
from validation import assign_time_folds, evaluate_predictions, CANDIDATE_TYPES, N_FOLDS

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"

t0 = time.time()
train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
folds = assign_time_folds(train_pd['step'].values, N_FOLDS)

# --- Benchmark 0A: Raw features only ---
type_map = {'PAYMENT': 0, 'TRANSFER': 1, 'CASH_OUT': 2, 'CASH_IN': 3, 'DEBIT': 4}
X_raw = pd.DataFrame({
    'type_id': train_pd['type'].map(type_map).astype(np.int8),
    'amount': train_pd['amount'].astype(np.float32),
    'log_amt': np.log1p(train_pd['amount']).astype(np.float32),
    'hour': (train_pd['step'] % 24).astype(np.int8),
    'sin_h': np.sin(2 * np.pi * (train_pd['step'] % 24) / 24.0).astype(np.float32),
    'cos_h': np.cos(2 * np.pi * (train_pd['step'] % 24) / 24.0).astype(np.float32),
})

cand_mask = train_pd['type'].isin(CANDIDATE_TYPES).values
y_all = train_pd['isFraud'].values
oof_raw = np.zeros(len(train_pd), dtype=np.float64)

params = {
    'objective': 'binary',
    'metric': 'average_precision',
    'learning_rate': 0.05,
    'num_leaves': 63,
    'min_child_samples': 50,
    'n_estimators': 300,
    'n_jobs': -1,
    'random_state': 42,
    'verbose': -1,
}

for f in range(N_FOLDS):
    tr_idx = (folds != f) & cand_mask
    va_idx = (folds == f) & cand_mask
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_raw.loc[tr_idx], y_all[tr_idx],
        eval_set=[(X_raw.loc[va_idx], y_all[va_idx])],
        callbacks=[lgb.early_stopping(30, verbose=False)]
    )
    oof_raw[va_idx] = model.predict_proba(X_raw.loc[va_idx])[:, 1]

evaluate_predictions(train_pd, oof_raw, folds, label="v0_raw (Raw Columns Only)")
print(f"Elapsed: {time.time() - t0:.1f}s")
