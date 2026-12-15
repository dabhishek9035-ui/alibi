import numpy as np
import pandas as pd
import polars as pl

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"

train = pd.read_csv(f"{DATA_DIR}/train.csv")
test = pd.read_csv(f"{DATA_DIR}/test.csv")
full = pd.concat([train.assign(is_test=0), test.assign(isFraud=-1, is_test=1)], ignore_index=True)
oof = np.load(f"{OUT_DIR}/oof_lgb_v1.npy")
X_tr = pl.read_parquet(f"{DATA_DIR}/features_v1.parquet").to_pandas().iloc[:len(train)]

# Fix circ_dist on the fly to see true circ_dist of the 40 CASH_OUT FNs!
fns_co = train[(train['isFraud'] == 1) & (train['type'] == 'CASH_OUT') & (oof < 0.05)].copy()
fns_co['pred'] = oof[fns_co.index]
for c in ['pair_undir_cnt', 'm1_bwd_ratio', 'pt_bwd_ratio', 'amt_to_clean_med', 'amt_to_orig_type_med',
          'clean_h_pm1_cnt_loo', 'w6_orig_ntr', 'w12_orig_mule_hits', 'orig_mule_pt_cnt', 'orig_in_ntr_amt_w12']:
    fns_co[c] = X_tr.loc[fns_co.index, c].values

print(f"=== ALL {len(fns_co)} CASH_OUT FALSE NEGATIVES (pred < 0.05) ===")
print("How many have pt_bwd_ratio > 0.75 (i.e. had an incoming TRANSFER within 48h)?:", (fns_co['pt_bwd_ratio'] > 0.75).sum())
print("How many have NO incoming TRANSFER match (pt_bwd_ratio < 0)?:", (fns_co['pt_bwd_ratio'] < 0).sum())

no_pt = fns_co[fns_co['pt_bwd_ratio'] < 0]
print("\n--- CASH_OUT FNs WITHOUT Pass-Through (ATO CASH_OUTs!): ---")
print(no_pt[['step', 'amount', 'nameOrig', 'nameDest', 'pred', 'pair_undir_cnt', 'amt_to_clean_med',
             'amt_to_orig_type_med', 'clean_h_pm1_cnt_loo', 'w6_orig_ntr']].to_string())

# Check CASH_OUT-specific clean baseline for those no_pt accounts!
for idx, r in no_pt.head(10).iterrows():
    acct = int(r['nameOrig'])
    st = int(r['step'])
    h = full[(full['nameOrig'] == acct) | (full['nameDest'] == acct)].sort_values('step')
    co_ci = h[(h['nameOrig'] == acct) & (h['type'].isin(['CASH_OUT', 'CASH_IN']))]
    print(f"\nAcct {acct} at step={st} (hr={st%24}) amt={r['amount']}: ALL 30d CASH_OUT/CASH_IN rows (n={len(co_ci)}):")
    print(co_ci[['step', 'type', 'amount', 'nameDest', 'isFraud']].to_string())

# Check PAYMENT fraud exact micro-probe threshold across ALL 1244 PAYMENT frauds!
pay_f = train[(train['isFraud'] == 1) & (train['type'] == 'PAYMENT')]['amount']
pay_small = pay_f[pay_f < 50]
pay_big = pay_f[pay_f >= 50]
print("\n=== PAYMENT FRAUD EXACT AMOUNT SPLIT ===")
print(f"Small probes (<50): n={len(pay_small)}, min={pay_small.min():.2f}, p95={np.quantile(pay_small,0.95):.2f}, p99={np.quantile(pay_small,0.99):.2f}, max={pay_small.max():.2f}")
print(f"Large hits (>=50):  n={len(pay_big)}, min={pay_big.min():.2f}, p05={np.quantile(pay_big,0.05):.2f}, med={pay_big.median():.2f}, max={pay_big.max():.2f}")
