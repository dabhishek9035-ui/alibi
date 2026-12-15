import pandas as pd
import numpy as np

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
train = pd.read_csv(f"{DATA_DIR}/train.csv")
test = pd.read_csv(f"{DATA_DIR}/test.csv")
full = pd.concat([train.assign(is_test=0), test.assign(isFraud=-1, is_test=1)], ignore_index=True)

print("=== 1. TRACE RECIPIENTS OF THE SUBTLE FRAUDS FROM PHASE 2 ===")
for dest in [25656350, 37226939, 59594330, 53297363, 86796650, 22336829, 67891269, 35623130, 65908522]:
    sub = full[(full['nameOrig'] == dest) | (full['nameDest'] == dest)].sort_values('step')
    print(f"\nAccount {dest}: total txns in full={len(sub)} (as orig={(sub['nameOrig']==dest).sum()}, as dest={(sub['nameDest']==dest).sum()})")
    print(sub.head(20).to_string())

print("\n=== 2. INSPECT ACCOUNT ROLES IN FULL DATASET (train + test) ===")
orig_counts = full['nameOrig'].value_counts()
dest_counts = full['nameDest'].value_counts()
all_accts = pd.DataFrame(index= sorted(list(set(full['nameOrig']) | set(full['nameDest']))))
all_accts['n_orig'] = orig_counts.reindex(all_accts.index, fill_value=0)
all_accts['n_dest'] = dest_counts.reindex(all_accts.index, fill_value=0)
all_accts['n_total'] = all_accts['n_orig'] + all_accts['n_dest']

# Check train fraud involvement per account
orig_f = train.groupby('nameOrig')['isFraud'].sum()
dest_f = train.groupby('nameDest')['isFraud'].sum()
all_accts['f_orig'] = orig_f.reindex(all_accts.index, fill_value=0)
all_accts['f_dest'] = dest_f.reindex(all_accts.index, fill_value=0)
all_accts['has_fraud'] = ((all_accts['f_orig'] + all_accts['f_dest']) > 0).astype(int)

print("Account categories by (n_orig == 0) vs (n_orig > 0):")
print("Pure recipients (n_orig == 0):", (all_accts['n_orig'] == 0).sum())
print("Pure senders (n_dest == 0):", (all_accts['n_dest'] == 0).sum())
print("Both (n_orig > 0 & n_dest > 0):", ((all_accts['n_orig'] > 0) & (all_accts['n_dest'] > 0)).sum())

print("\nDistribution of n_total across all accounts:")
print(all_accts['n_total'].describe())
print("Accounts with n_total <= 10:")
low_tx = all_accts[all_accts['n_total'] <= 10]
print(low_tx.groupby('n_total')[['f_orig', 'f_dest', 'has_fraud']].agg({'f_orig': 'sum', 'f_dest': 'sum', 'has_fraud': ['count', 'mean']}))

print("\n=== 3. INSPECT PAYMENT FRAUDS IN DETAIL ===")
pay_frauds = train[(train['type'] == 'PAYMENT') & (train['isFraud'] == 1)]
print("Total PAYMENT frauds:", len(pay_frauds), "Unique nameOrig:", pay_frauds['nameOrig'].nunique(), "Unique nameDest:", pay_frauds['nameDest'].nunique())
print("Fraud count per nameOrig for PAYMENT frauds:")
print(pay_frauds['nameOrig'].value_counts().value_counts().head(20))

for acct in pay_frauds['nameOrig'].unique()[:5]:
    hist = train[(train['nameOrig'] == acct) | (train['nameDest'] == acct)].sort_values('step')
    f_steps = hist.loc[hist['isFraud'] == 1, 'step']
    s0, s1 = f_steps.min() - 12, f_steps.max() + 12
    legit = hist[hist['isFraud'] == 0]
    print(f"\nPAYMENT fraud account {acct}: total={len(hist)}, frauds={hist['isFraud'].sum()}, legit amt med={legit['amount'].median():.2f}, legit hours={sorted(legit['step'].mod(24).unique().tolist())}")
    print(hist[(hist['step'] >= s0) & (hist['step'] <= s1)].to_string())

print("\n=== 4. INSPECT CASH_OUT FRAUDS IN DETAIL ===")
co_frauds = train[(train['type'] == 'CASH_OUT') & (train['isFraud'] == 1)]
print("Total CASH_OUT frauds:", len(co_frauds), "Unique nameOrig:", co_frauds['nameOrig'].nunique(), "Unique nameDest:", co_frauds['nameDest'].nunique())
print("How many CASH_OUT fraud nameOrig have total txns <= 10 in full?:",
      co_frauds['nameOrig'].map(all_accts['n_total']).le(10).sum(), "/", len(co_frauds))
for acct in co_frauds['nameOrig'].unique()[:6]:
    hist = train[(train['nameOrig'] == acct) | (train['nameDest'] == acct)].sort_values('step')
    f_steps = hist.loc[hist['isFraud'] == 1, 'step']
    s0, s1 = f_steps.min() - 12, f_steps.max() + 12
    legit = hist[hist['isFraud'] == 0]
    med = legit['amount'].median() if len(legit) else -1
    hrs = sorted(legit['step'].mod(24).unique().tolist()) if len(legit) else []
    print(f"\nCASH_OUT fraud account {acct}: total={len(hist)}, frauds={hist['isFraud'].sum()}, legit amt med={med:.2f}, legit hours={hrs}")
    print(hist[(hist['step'] >= s0) & (hist['step'] <= s1)].to_string())

print("\n=== 5. CHECK ID / ACCOUNT ID / AMOUNT QUIRKS ===")
print("Check if nameOrig or nameDest numeric value correlates with role (pure recipient vs user vs low_tx):")
pure_dest = all_accts[all_accts['n_orig'] == 0]
low_user = all_accts[(all_accts['n_orig'] > 0) & (all_accts['n_total'] <= 10)]
reg_user = all_accts[all_accts['n_total'] > 20]
print("pure_dest index min/max/med:", pure_dest.index.min(), pure_dest.index.max(), np.median(pure_dest.index))
print("low_user index min/max/med:", low_user.index.min(), low_user.index.max(), np.median(low_user.index))
print("reg_user index min/max/med:", reg_user.index.min(), reg_user.index.max(), np.median(reg_user.index))

print("\nCheck amount cents / modulo / exactness:")
print("Fraud round integer amounts fraction:", (train.loc[train['isFraud']==1, 'amount'] % 1 == 0).mean())
print("Legit round integer amounts fraction:", (train.loc[train['isFraud']==0, 'amount'] % 1 == 0).mean())
