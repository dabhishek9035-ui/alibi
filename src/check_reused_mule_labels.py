import pandas as pd
import numpy as np

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
train = pd.read_csv(f"{DATA_DIR}/train.csv")
test = pd.read_csv(f"{DATA_DIR}/test.csv")

# Test on Fold 4 (step >= 404) using strictly causal past labels (step <= 403)!
past = train[train['step'] <= 403]
fut = train[train['step'] >= 404].copy()

# Confirmed pass-through/mule frauds vs ATO/burst frauds in `past`:
# Distinguish:
#   1) Confirmed fraud recipient (as nameDest in TRANSFER where isFraud==1) -> Reused Ring Mule!
#   2) Confirmed fraud sender in CASH_OUT where isFraud==1 -> Reused Ring Mule or past ATO victim!
past_tr_f_dest = past[(past['type'] == 'TRANSFER') & (past['isFraud'] == 1)].groupby('nameDest').size()
past_co_f_orig = past[(past['type'] == 'CASH_OUT') & (past['isFraud'] == 1)].groupby('nameOrig').size()
past_tr_f_orig = past[(past['type'] == 'TRANSFER') & (past['isFraud'] == 1)].groupby('nameOrig').size()

fut['past_f_tr_dest'] = fut['nameDest'].map(past_tr_f_dest).fillna(0)
fut['past_f_orig_was_tr_dest'] = fut['nameOrig'].map(past_tr_f_dest).fillna(0)
fut['past_f_co_orig'] = fut['nameOrig'].map(past_co_f_orig).fillna(0)

print("=== CAUSAL LABEL SIGNAL ON FUTURE HOLDOUT FOLD 4 (step 404..503, using step <= 403 labels) ===")
print("1. TRANSFERs in Fold 4 where nameDest had >=1 past fraud TRANSFER as dest:")
sub1 = fut[(fut['type'] == 'TRANSFER') & (fut['past_f_tr_dest'] >= 1)]
print(f"   Count={len(sub1)}, Fraud rate={sub1['isFraud'].mean():.4f} ({sub1['isFraud'].sum()}/{len(sub1)})")
sub1_ge2 = fut[(fut['type'] == 'TRANSFER') & (fut['past_f_tr_dest'] >= 2)]
print(f"   With >=2 past fraud TRANSFER as dest: Count={len(sub1_ge2)}, Fraud rate={sub1_ge2['isFraud'].mean():.4f} ({sub1_ge2['isFraud'].sum()}/{len(sub1_ge2)})")

print("2. CASH_OUTs in Fold 4 where nameOrig had >=1 past fraud TRANSFER as dest (i.e. confirmed past mule!):")
sub2 = fut[(fut['type'] == 'CASH_OUT') & (fut['past_f_orig_was_tr_dest'] >= 1)]
print(f"   Count={len(sub2)}, Fraud rate={sub2['isFraud'].mean():.4f} ({sub2['isFraud'].sum()}/{len(sub2)})")

# Check SEAM CROSSING: incoming TRANSFER in [380..403] (past!) matched to CASH_OUT/TRANSFER in [404..440] (future!)
seam_in = past[(past['step'] >= 360) & (past['type'] == 'TRANSFER')][['step', 'amount', 'nameDest', 'isFraud']].rename(
    columns={'step': 'in_s', 'amount': 'in_amt', 'nameDest': 'acct', 'isFraud': 'known_in_fraud'}
)
seam_out = fut[(fut['step'] <= 450) & (fut['type'].isin(['TRANSFER', 'CASH_OUT']))][['step', 'type', 'amount', 'nameOrig', 'isFraud']].rename(
    columns={'step': 'out_s', 'amount': 'out_amt', 'nameOrig': 'acct'}
)
sm = seam_in.merge(seam_out, on='acct')
sm['dt'] = sm['out_s'] - sm['in_s']
sm['rat'] = sm['out_amt'] / sm['in_amt']
sm = sm[(sm['dt'].between(0, 48)) & (sm['rat'].between(0.85, 1.005))]
print("\n=== SEAM-CROSSING EXACT KNOWN LABELS (step <= 403 -> step >= 404) ===")
print(sm.groupby('known_in_fraud')['isFraud'].agg(['count', 'sum', 'mean']))

# Check how many seam-crossing matches exist at the REAL train->test boundary (step <= 503 -> step >= 504)!
real_in = train[(train['step'] >= 460) & (train['type'] == 'TRANSFER')][['step', 'amount', 'nameDest', 'isFraud']].rename(
    columns={'step': 'in_s', 'amount': 'in_amt', 'nameDest': 'acct', 'isFraud': 'known_in_fraud'}
)
real_out = test[(test['step'] <= 550) & (test['type'].isin(['TRANSFER', 'CASH_OUT']))][['id', 'step', 'type', 'amount', 'nameOrig']].rename(
    columns={'step': 'out_s', 'amount': 'out_amt', 'nameOrig': 'acct'}
)
rsm = real_in.merge(real_out, on='acct')
rsm['dt'] = rsm['out_s'] - rsm['in_s']
rsm['rat'] = rsm['out_amt'] / rsm['in_amt']
rsm = rsm[(rsm['dt'].between(0, 48)) & (rsm['rat'].between(0.85, 1.005))]
print("\n=== REAL TRAIN->TEST SEAM MATCHES (step <= 503 -> step >= 504) ===")
print(rsm['known_in_fraud'].value_counts().to_dict())
