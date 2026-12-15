import pandas as pd
import numpy as np

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
train = pd.read_csv(f"{DATA_DIR}/train.csv")
test = pd.read_csv(f"{DATA_DIR}/test.csv")
full = pd.concat([train.assign(is_test=0), test.assign(isFraud=-1, is_test=1)], ignore_index=True)

print("=== 1. PAYROLL (10235881) vs STRUCTURING (30352495, 38889788) ===")
for acct, label in [(10235881, "PAYROLL LEGIT"), (30352495, "STRUCTURING FRAUD 1"), (38889788, "STRUCTURING FRAUD 2")]:
    h = full[(full['nameOrig'] == acct) | (full['nameDest'] == acct)].sort_values('step')
    print(f"\n--- {label}: Account {acct} (full len={len(h)}) ---")
    print("As orig types:", h[h['nameOrig']==acct]['type'].value_counts().to_dict())
    print("As dest types:", h[h['nameDest']==acct]['type'].value_counts().to_dict())
    print(h.head(35).to_string())

print("\n=== 2. SHOPPING SPREE (12690638, 10242661) vs TESTING BURST (10494574) ===")
for acct, label in [(12690638, "SHOPPING SPREE 1"), (10242661, "SHOPPING SPREE 2"), (10494574, "TESTING BURST")]:
    h = train[(train['nameOrig'] == acct) | (train['nameDest'] == acct)].sort_values('step')
    print(f"\n--- {label}: Account {acct} (train len={len(h)}) ---")
    print(h.head(30).to_string())

print("\n=== 3. ACCOUNT TAKEOVER (80604704, 21934554) ===")
for acct in [80604704, 21934554]:
    h = train[(train['nameOrig'] == acct) | (train['nameDest'] == acct)].sort_values('step')
    print(f"\n--- ATO Account {acct} (train len={len(h)}, frauds={h['isFraud'].sum()}) ---")
    print(h.to_string())

print("\n=== 4. REUSED MULES & RING STRUCTURE IN TRAIN ===")
# Find accounts involved in >= 5 frauds as dest or orig (excluding PAYMENT bursts & pure cashout agents)
tr_f = train[(train['type'] == 'TRANSFER') & (train['isFraud'] == 1)]
co_f = train[(train['type'] == 'CASH_OUT') & (train['isFraud'] == 1)]
tr_dest_f_cnt = tr_f['nameDest'].value_counts()
print("Top 25 TRANSFER fraud recipients (reused mules!):")
print(tr_dest_f_cnt.head(25).to_dict())
print("How many TRANSFER fraud recipients receive >= 4 fraud transfers in train?:", (tr_dest_f_cnt >= 4).sum(),
      "covering how many TRANSFER frauds?:", tr_dest_f_cnt[tr_dest_f_cnt >= 4].sum())

# Check if reused mules in train ALSO appear in test!
reused_mules = set(tr_dest_f_cnt[tr_dest_f_cnt >= 4].index)
test_mule_tx = test[(test['nameOrig'].isin(reused_mules)) | (test['nameDest'].isin(reused_mules))]
print("Reused mules count:", len(reused_mules), "Transactions in test involving them:", len(test_mule_tx))

# Inspect one reused mule's fraud vs legit transactions in detail (47147534)
h_mule = train[(train['nameOrig'] == 47147534) | (train['nameDest'] == 47147534)].sort_values('step')
print("\n--- Reused Mule 47147534 ALL FRAUD ROWS + adjacent rows ---")
print(h_mule[h_mule['isFraud'] == 1].to_string())

print("\n=== 5. CHECK PASS-THROUGH TRANSFERS (LEGIT vs FRAUD) ===")
# Find cases where account X receives a TRANSFER at step t and sends TRANSFER or CASH_OUT at step t..t+6
tr_in = train[train['type'] == 'TRANSFER'][['step', 'amount', 'nameOrig', 'nameDest', 'isFraud']].rename(
    columns={'step': 'in_step', 'amount': 'in_amt', 'nameOrig': 'sender', 'nameDest': 'acct', 'isFraud': 'in_fraud'}
)
out_tx = train[train['type'].isin(['TRANSFER', 'CASH_OUT'])][['step', 'type', 'amount', 'nameOrig', 'nameDest', 'isFraud']].rename(
    columns={'step': 'out_step', 'type': 'out_type', 'amount': 'out_amt', 'nameOrig': 'acct', 'nameDest': 'receiver', 'isFraud': 'out_fraud'}
)
merged = tr_in.merge(out_tx, on='acct')
merged['dt'] = merged['out_step'] - merged['in_step']
merged['ratio'] = merged['out_amt'] / merged['in_amt']
pt = merged[(merged['dt'] >= 0) & (merged['dt'] <= 6) & (merged['ratio'].between(0.80, 1.05))]
print("Pass-through candidates (dt in 0..6, ratio in 0.80..1.05):", len(pt))
print(pt.groupby(['in_fraud', 'out_fraud', 'out_type']).agg(
    n=('dt', 'count'), dt_med=('dt', 'median'), ratio_min=('ratio', 'min'), ratio_med=('ratio', 'median'), ratio_max=('ratio', 'max')
))
print("\nSample LEGIT pass-throughs (in_fraud=0, out_fraud=0):")
print(pt[(pt['in_fraud']==0) & (pt['out_fraud']==0)].head(15).to_string())
print("\nSample FRAUD pass-throughs (in_fraud=1, out_fraud=1):")
print(pt[(pt['in_fraud']==1) & (pt['out_fraud']==1)].head(15).to_string())
