import pandas as pd
import numpy as np

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
train = pd.read_csv(f"{DATA_DIR}/train.csv")
test = pd.read_csv(f"{DATA_DIR}/test.csv")
full = pd.concat([train.assign(is_test=0), test.assign(isFraud=-1, is_test=1)], ignore_index=True)

pair_cnt = full.groupby(['nameOrig', 'nameDest']).size()
train['pair_cnt'] = train.set_index(['nameOrig', 'nameDest']).index.map(pair_cnt)

print("=== 1. INSPECT PAYROLL ACCOUNT 10235881 AROUND STEP 299..301 ===")
h_pay = full[(full['nameOrig'] == 10235881) | (full['nameDest'] == 10235881)].sort_values('step')
print(h_pay[h_pay['step'].between(270, 320)].to_string())
print("Does 10235881 have OTHER payroll runs in full (step 0..719)?")
print(h_pay[h_pay['type'] == 'TRANSFER'].groupby('step').agg(
    n=('amount', 'count'), as_orig=('nameOrig', lambda s: (s==10235881).sum()), amt_med=('amount', 'median'), isFraud=('isFraud', 'max')
).query("n >= 2").to_string())

print("\n=== 2. INSPECT ALL LEGIT SINGLE-STEP TRANSFER BURSTS (n >= 4, pair_cnt==1) ===")
tr = train[train['type'] == 'TRANSFER'].copy()
tr_b = tr.groupby(['nameOrig', 'step']).agg(
    n=('isFraud', 'count'), f=('isFraud', 'sum'), p1=('pair_cnt', lambda s: (s==1).sum()),
    amt_mean=('amount', 'mean'), amt_std=('amount', 'std')
).reset_index()
print("Legit bursts with n >= 4 and p1 >= 3:")
legit_b = tr_b[(tr_b['f'] == 0) & (tr_b['n'] >= 4) & (tr_b['p1'] >= 3)]
print("Count:", len(legit_b), "Unique accounts:", legit_b['nameOrig'].nunique())
print(legit_b.head(25).to_string())

for acct in legit_b['nameOrig'].unique()[:3]:
    h = full[(full['nameOrig'] == acct) | (full['nameDest'] == acct)].sort_values('step')
    bs = legit_b.loc[legit_b['nameOrig'] == acct, 'step'].iloc[0]
    print(f"\nLegit Payroll burst account {acct} around step {bs}:")
    print(h[h['step'].between(bs-10, bs+10)].to_string())

print("\n=== 3. COMPARE WITH STRUCTURING ACCOUNTS (30352495 around 471, 10456009 around 439..465) ===")
for acct, bs in [(30352495, 471), (10456009, 445), (38889788, 10)]:
    h = train[(train['nameOrig'] == acct) | (train['nameDest'] == acct)].sort_values('step')
    print(f"\nStructuring account {acct} around step {bs}:")
    print(h[h['step'].between(bs-15, bs+15)].to_string())
