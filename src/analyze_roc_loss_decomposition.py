import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score, average_precision_score
from validation import assign_time_folds, N_FOLDS

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"

train = pd.read_csv(f"{DATA_DIR}/train.csv")
oof = np.load(f"{OUT_DIR}/oof_champion.npy")
X_v2 = pl.read_parquet(f"{DATA_DIR}/features_v2.parquet").to_pandas().iloc[:len(train)]
folds = assign_time_folds(train['step'].values, N_FOLDS)
y = train['isFraud'].values

neg_preds = np.sort(oof[y == 0])
n_neg = len(neg_preds)
pos_idx = np.flatnonzero(y == 1)
pos_preds = oof[pos_idx]
n_pos = len(pos_idx)

# For each positive, count how many negatives strictly beat it!
neg_above = n_neg - np.searchsorted(neg_preds, pos_preds, side='right')
roc_err_contrib = neg_above / (n_neg * n_pos)
total_roc_err = roc_err_contrib.sum()

print(f"Total 1 - ROC-AUC = {1 - roc_auc_score(y, oof):.10f} (decomp sum = {total_roc_err:.10f})")
order = np.argsort(-neg_above)
cum_share = np.cumsum(roc_err_contrib[order]) / total_roc_err

for k in [5, 10, 20, 30, 50]:
    print(f"  Top {k:2d} worst positives explain {cum_share[k-1]*100:.2f}% of ALL (1 - ROC-AUC) error!")

print("\n===Breakdown of (1 - ROC-AUC) error by Positive Type ===")
pos_df = train.iloc[pos_idx].copy()
pos_df['pred'] = pos_preds
pos_df['neg_above'] = neg_above
pos_df['err_pct'] = roc_err_contrib / total_roc_err * 100.0
pos_df['fold'] = folds[pos_idx]
for c in ['pair_undir_cnt', 'pair_undir_span', 'amt_to_clean_mod_med', 'amt_to_clean_mod_max_loo',
          'amt_to_ot_loo_max', 'orig_hour_circ_dist', 'orig_min_dist_clean_h',
          'm1_fwd_ratio', 'm1_bwd_ratio', 'pt_bwd_ratio', 'orig_pure_mule_cnt', 'dest_pure_mule_cnt',
          'w6_np_drain_to_clean_med', 'mod_loyalty_broken']:
    pos_df[c] = X_v2.iloc[pos_idx][c].values

print(pos_df.groupby('type')['err_pct'].agg(['count', 'sum']).to_string())

print("\n=== TOP 35 WORST POSITIVES DRIVING 95% OF (1 - ROC-AUC) ===")
worst = pos_df.sort_values('neg_above', ascending=False).head(35)
cols_show = ['fold', 'step', 'type', 'amount', 'nameOrig', 'nameDest', 'pred', 'neg_above', 'err_pct',
             'pair_undir_cnt', 'amt_to_clean_mod_med', 'amt_to_clean_mod_max_loo',
             'orig_hour_circ_dist', 'orig_min_dist_clean_h', 'pt_bwd_ratio', 'm1_fwd_ratio',
             'orig_pure_mule_cnt', 'dest_pure_mule_cnt']
print(worst[cols_show].to_string())

# Also check: what is the negative prediction distribution by type?!
print("\n=== NEGATIVE PREDICTION QUANTILES BY TYPE (Cross-Type Calibration Check!) ===")
for t in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
    neg_t = oof[(y == 0) & (train['type'].values == t)]
    print(f"  Neg {t:8s} (n={len(neg_t):6d}): q50={np.quantile(neg_t,0.50):.7f} | q90={np.quantile(neg_t,0.90):.7f} | q99={np.quantile(neg_t,0.99):.6f} | q99.9={np.quantile(neg_t,0.999):.5f} | mean={neg_t.mean():.6f}")
