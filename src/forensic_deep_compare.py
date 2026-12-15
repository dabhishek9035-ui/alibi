import pandas as pd
import numpy as np

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
train = pd.read_csv(f"{DATA_DIR}/train.csv")
test = pd.read_csv(f"{DATA_DIR}/test.csv")
full = pd.concat([train.assign(is_test=0), test.assign(isFraud=-1, is_test=1)], ignore_index=True)

pair_cnt = full.groupby(['nameOrig', 'nameDest']).size()
train['p_dir'] = train.set_index(['nameOrig', 'nameDest']).index.map(pair_cnt)

print("=== 1. COMPARE ALL PASS-THROUGHS OF 91782000, 11689246, 23905539 (FRAUD vs LEGIT!) ===")
for acct in [91782000, 11689246, 23905539]:
    h = train[(train['nameOrig'] == acct) | (train['nameDest'] == acct)].sort_values('step')
    tc = h[h['type'].isin(['TRANSFER', 'CASH_OUT'])]
    print(f"\n--- Account {acct}: ALL TRANSFER & CASH_OUT rows (len={len(tc)}) ---")
    print(tc[['id', 'step', 'type', 'amount', 'nameOrig', 'nameDest', 'p_dir', 'isFraud']].to_string())

print("\n=== 2. CHECK CASH_OUT AGENT & MERCHANT FRAUD RATES IN TRAIN ===")
co_dest = train[train['type'] == 'CASH_OUT'].groupby('nameDest')['isFraud'].agg(['count', 'sum', 'mean'])
print("CASH_OUT agent fraud rate summary across", len(co_dest), "agents:")
print(co_dest['mean'].describe())
print("Top 15 highest fraud-rate CASH_OUT agents:")
print(co_dest.sort_values('mean', ascending=False).head(15).to_string())

pay_dest = train[train['type'] == 'PAYMENT'].groupby('nameDest')['isFraud'].agg(['count', 'sum', 'mean'])
print("\nPAYMENT merchant fraud rate summary across", len(pay_dest), "merchants:")
print(pay_dest['mean'].describe())
print("Top 10 highest fraud-rate PAYMENT merchants:")
print(pay_dest.sort_values('mean', ascending=False).head(10).to_string())

print("\n=== 3. CHECK RUNNING WALLET BALANCE FOR 26345649, 91782000, 11689246 ===")
for acct in [26345649, 91782000, 11689246]:
    h = train[(train['nameOrig'] == acct) | (train['nameDest'] == acct)].sort_values('step').copy()
    # Inflow to acct: CASH_IN (where nameOrig==acct!) + TRANSFER where nameDest==acct
    inflow = np.where((h['type'] == 'CASH_IN') & (h['nameOrig'] == acct), h['amount'],
             np.where((h['type'] == 'TRANSFER') & (h['nameDest'] == acct), h['amount'], 0.0))
    outflow = np.where((h['type'].isin(['PAYMENT', 'DEBIT', 'CASH_OUT', 'TRANSFER'])) & (h['nameOrig'] == acct), h['amount'], 0.0)
    h['net'] = inflow - outflow
    h['cum_bal'] = h['net'].cumsum()
    print(f"\nWallet trace for {acct} around fraud rows:")
    f_idx = h.index[h['isFraud'] == 1]
    print(h.loc[f_idx][['step', 'type', 'amount', 'net', 'cum_bal', 'p_dir', 'isFraud']].head(15).to_string())

print("\n=== 4. CHECK EXACT RATIO (out_amt / in_amt) & FEE FORMULA ON FRAUD VS LEGIT PASS-THROUGHS ===")
tr_in = train[train['type'] == 'TRANSFER'][['step', 'amount', 'nameOrig', 'nameDest', 'p_dir', 'isFraud']].rename(
    columns={'step': 'in_s', 'amount': 'in_amt', 'nameOrig': 'u', 'nameDest': 'm', 'p_dir': 'in_p', 'isFraud': 'in_f'}
)
tc_out = train[train['type'].isin(['TRANSFER', 'CASH_OUT'])][['step', 'type', 'amount', 'nameOrig', 'nameDest', 'p_dir', 'isFraud']].rename(
    columns={'step': 'out_s', 'type': 'out_t', 'amount': 'out_amt', 'nameOrig': 'm', 'nameDest': 'v', 'p_dir': 'out_p', 'isFraud': 'out_f'}
)
mp = tr_in.merge(tc_out, on='m')
mp['dt'] = mp['out_s'] - mp['in_s']
mp['ratio'] = mp['out_amt'] / mp['in_amt']
mp['diff'] = mp['in_amt'] - mp['out_amt']
sub_mp = mp[(mp['dt'].between(0, 24)) & (mp['in_p'] == 1) & (mp['out_p'] == 1) & (mp['ratio'].between(0.85, 1.01))]
print("Both p_dir==1 pass-throughs count by (in_f, out_f):")
print(sub_mp.groupby(['in_f', 'out_f'])[['dt', 'ratio', 'diff', 'in_amt']].agg(['count', 'min', 'median', 'max']))
print("\n20 Legit (0, 0) both-p1 pass-throughs:")
print(sub_mp[(sub_mp['in_f']==0) & (sub_mp['out_f']==0)].head(20).to_string())
print("\n20 Fraud (1, 1) both-p1 pass-throughs (where m has >20 txns):")
orig_vc = full['nameOrig'].value_counts()
sub_mp['m_orig_cnt'] = sub_mp['m'].map(orig_vc)
print(sub_mp[(sub_mp['in_f']==1) & (sub_mp['out_f']==1) & (sub_mp['m_orig_cnt'] > 20)].head(20).to_string())
