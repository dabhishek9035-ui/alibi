import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from validation import assign_time_folds, N_FOLDS

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"

train = pd.read_csv(f"{DATA_DIR}/train.csv")
oof = np.load(f"{OUT_DIR}/oof_lgb_v1.npy")
folds = assign_time_folds(train['step'].values, N_FOLDS)
y = train['isFraud'].values

print("=== FOLD-BY-FOLD PR-AUC AND ROC-AUC OF v1_lgb ===")
for f in range(N_FOLDS):
    m = folds == f
    print(f"  Fold {f}: PR-AUC = {average_precision_score(y[m], oof[m]):.8f} | ROC-AUC = {roc_auc_score(y[m], oof[m]):.10f}")
print(f"  OVERALL: PR-AUC = {average_precision_score(y, oof):.8f} | ROC-AUC = {roc_auc_score(y, oof):.10f}")

print("\n=== ERROR COUNT SUMMARY OF v1_lgb ===")
print("Positives (4797 total) with pred > 0.50:", (oof[y==1] > 0.50).sum())
print("Positives with pred in [0.05, 0.50]:", ((oof[y==1] >= 0.05) & (oof[y==1] <= 0.50)).sum())
print("Positives with pred < 0.05:", (oof[y==1] < 0.05).sum())
print("Positives with pred < 0.005:", (oof[y==1] < 0.005).sum())
print("Negatives with pred > 0.50:", (oof[y==0] > 0.50).sum())
print("Negatives with pred > 0.90:", (oof[y==0] > 0.90).sum())

print("\nBreakdown of Positives with pred < 0.05 by type:")
fn_df = train[(y == 1) & (oof < 0.05)].copy()
fn_df['pred'] = oof[(y == 1) & (oof < 0.05)]
print(fn_df['type'].value_counts())

print("\nBreakdown of Negatives with pred > 0.50 by type:")
fp_df = train[(y == 0) & (oof > 0.50)].copy()
fp_df['pred'] = oof[(y == 0) & (oof > 0.50)]
print(fp_df['type'].value_counts())

# Check raw string formatting in train.csv (first 50k rows) just in case
with open(f"{DATA_DIR}/train.csv", "r") as fh:
    hdr = fh.readline()
    dec_len_0, dec_len_1 = [], []
    for _ in range(100000):
        line = fh.readline().strip().split(",")
        amt_str = line[3]
        lbl = int(line[6])
        dlen = len(amt_str.split(".")[1]) if "." in amt_str else 0
        if lbl == 0:
            dec_len_0.append(dlen)
        else:
            dec_len_1.append(dlen)
print("\nRaw CSV decimal string length dist (0 vs 1):",
      pd.Series(dec_len_0).value_counts(normalize=True).round(4).to_dict(),
      pd.Series(dec_len_1).value_counts(normalize=True).round(4).to_dict())
