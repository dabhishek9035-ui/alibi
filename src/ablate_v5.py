import numpy as np, pandas as pd, polars as pl, lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score
from validation import assign_time_folds, N_FOLDS

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
tr = pd.read_csv(f"{DATA_DIR}/train.csv")
n = len(tr)
X5 = pl.read_parquet(f"{DATA_DIR}/features_v5_base.parquet").to_pandas().iloc[:n]
cols4 = pl.read_parquet(f"{DATA_DIR}/features_v4_base.parquet", n_rows=1).columns
y = tr['isFraud'].values
folds = assign_time_folds(tr['step'].values, N_FOLDS)
p = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_child_samples=20, subsample=0.85, subsample_freq=1,
         colsample_bytree=0.7, reg_lambda=3.0, n_jobs=8, verbose=-1, random_state=7)
for tp in ['CASH_OUT', 'TRANSFER']:
    m = tr['type'].values == tp
    for name, cols in [('v4', cols4), ('v5', list(X5.columns))]:
        oof = np.zeros(n)
        for f in range(N_FOLDS):
            trm, vam = m & (folds != f), m & (folds == f)
            d = lgb.Dataset(X5.loc[trm, cols].values, y[trm])
            dv = lgb.Dataset(X5.loc[vam, cols].values, y[vam], reference=d)
            b = lgb.train(p, d, 1500, valid_sets=[dv], callbacks=[lgb.early_stopping(60, verbose=False)])
            oof[vam] = b.predict(X5.loc[vam, cols].values, num_iteration=b.best_iteration)
        print(f"{tp:8s} {name}: ROC={roc_auc_score(y[m], oof[m]):.8f} PR={average_precision_score(y[m], oof[m]):.6f}", flush=True)
