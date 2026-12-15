import pandas as pd
import polars as pl
import numpy as np
from features import build_forensic_features

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
train = pd.read_csv(f"{DATA_DIR}/train.csv")
X_full_tr = pl.read_parquet(f"{DATA_DIR}/features_v1.parquet").to_pandas().iloc[:len(train)]
X_trunc_tr = build_forensic_features(train[['step', 'type', 'amount', 'nameOrig', 'nameDest']], verbose=False)

tail = train['step'] >= 480
f_tail = tail & (train['isFraud'] == 1)
print("Total rows in step 480..503:", tail.sum(), "Frauds:", f_tail.sum())
diff_m1 = (X_full_tr.loc[f_tail, 'm1_fwd_bn'].values != X_trunc_tr.loc[f_tail, 'm1_fwd_bn'].values).sum()
print("Frauds in step 480..503 whose 1-to-1 forward match crossed step 504 boundary:", diff_m1, "/", f_tail.sum())
