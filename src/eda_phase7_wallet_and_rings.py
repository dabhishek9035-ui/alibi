import polars as pl
import pandas as pd
import numpy as np

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
train = pd.read_csv(f"{DATA_DIR}/train.csv")
test = pd.read_csv(f"{DATA_DIR}/test.csv")

# 1. Inspect the ATO accounts from the 28 subtle rows!
for acct, fstep in [(10824187, 51), (89703466, 95), (51883355, 80), (10456009, 247), (25877416, 32)]:
    h = train[(train['nameOrig'] == acct) | (train['nameDest'] == acct)].sort_values('step')
    legit_orig = h[(h['isFraud'] == 0) & (h['nameOrig'] == acct)]
    hrs = sorted((legit_orig['step'] % 24).unique().tolist())
    co_legit = legit_orig[legit_orig['type'] == 'CASH_OUT']
    print(f"\n=== Account {acct} around step={fstep} (hour={fstep%24}) ===")
    print(f"Legit orig hours: {hrs}")
    print(f"Legit CASH_OUT count={len(co_legit)}, dests={co_legit['nameDest'].value_counts().to_dict()}, amts={co_legit['amount'].round(1).tolist()[:10]}")
    print("Window [fstep-12, fstep+12]:")
    print(h[h['step'].between(fstep-12, fstep+12)].to_string())

# 2. Check consecutive fraud step gaps on same nameOrig and same nameDest
f_orig = train[train['isFraud'] == 1].sort_values(['nameOrig', 'step'])
f_orig['dt'] = f_orig.groupby('nameOrig')['step'].diff()
dts = f_orig['dt'].dropna()
print("\n=== EPISODE CLUSTERING ===")
print("Same nameOrig consecutive fraud dt <= 12h:", (dts <= 12).sum(), "/", len(dts),
      "| 13..48h:", dts.between(13, 48).sum(), "| > 48h:", (dts > 48).sum())

# Who are the nameOrig with dt > 48h? Are they ALL reused mules?
reused_orig = set(f_orig.loc[f_orig['dt'] > 48, 'nameOrig'])
f_dest_set = set(train.loc[train['isFraud'] == 1, 'nameDest'])
print("Unique nameOrig with multiple fraud episodes (>48h apart):", len(reused_orig))
print("How many of those ALSO received a fraud TRANSFER as nameDest (i.e. are mules!)?:", len(reused_orig & f_dest_set))
not_mule_multi = reused_orig - f_dest_set
print("How many are NOT fraud recipients (victims hit twice across 21 days)?:", len(not_mule_multi))

# 3. Check pass-through dt distribution (up to 48h!)
tr_in = train[train['type'] == 'TRANSFER'][['step', 'amount', 'nameOrig', 'nameDest', 'isFraud']].rename(
    columns={'step': 'in_step', 'amount': 'in_amt', 'nameOrig': 'sender', 'nameDest': 'acct', 'isFraud': 'in_f'}
)
out_tx = train[train['type'].isin(['TRANSFER', 'CASH_OUT'])][['step', 'type', 'amount', 'nameOrig', 'nameDest', 'isFraud']].rename(
    columns={'step': 'out_step', 'type': 'out_type', 'amount': 'out_amt', 'nameOrig': 'acct', 'nameDest': 'receiver', 'isFraud': 'out_f'}
)
m = tr_in.merge(out_tx, on='acct')
m['dt'] = m['out_step'] - m['in_step']
m['ratio'] = m['out_amt'] / m['in_amt']
f_pt = m[(m['in_f'] == 1) & (m['out_f'] == 1) & (m['dt'].between(0, 48)) & (m['ratio'].between(0.5, 1.05))]
print("\nFraud pass-through dt quantiles (0..48h):", np.quantile(f_pt['dt'], [0, 0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]))
print("Fraud pass-through ratio quantiles:", np.quantile(f_pt['ratio'], [0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]).round(4))
l_pt = m[(m['in_f'] == 0) & (m['out_f'] == 0) & (m['dt'].between(0, 12)) & (m['ratio'].between(0.85, 1.00))]
print("Legit pass-through ratio quantiles (in 0.85..1.00):", np.quantile(l_pt['ratio'], [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]).round(4))
