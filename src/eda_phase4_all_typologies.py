import pandas as pd
import numpy as np

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
train = pd.read_csv(f"{DATA_DIR}/train.csv")
test = pd.read_csv(f"{DATA_DIR}/test.csv")
full = pd.concat([train.assign(is_test=0), test.assign(isFraud=-1, is_test=1)], ignore_index=True)

# Account stats across full 30-day simulation (unlabeled)
orig_cnt = full['nameOrig'].value_counts()
dest_cnt = full['nameDest'].value_counts()
accts = pd.DataFrame(index=sorted(list(set(full['nameOrig']) | set(full['nameDest']))))
accts['n_orig'] = orig_cnt.reindex(accts.index, fill_value=0)
accts['n_dest'] = dest_cnt.reindex(accts.index, fill_value=0)
accts['n_total'] = accts['n_orig'] + accts['n_dest']

# Pair counts across full 30-day simulation
pair_cnt = full.groupby(['nameOrig', 'nameDest']).size().rename('pair_cnt')
train = train.merge(pair_cnt, on=['nameOrig', 'nameDest'], how='left')
train['orig_n_total'] = train['nameOrig'].map(accts['n_total'])
train['dest_n_total'] = train['nameDest'].map(accts['n_total'])
train['orig_n_orig'] = train['nameOrig'].map(accts['n_orig'])
train['dest_n_orig'] = train['nameDest'].map(accts['n_orig'])

print("=== 1. PAIR COUNT & ACCOUNT COUNT FOR ALL 4,797 FRAUDS VS LEGIT ===")
print("Pair count distribution by (type, isFraud):")
for (t, f), grp in train[train['type'].isin(['PAYMENT', 'TRANSFER', 'CASH_OUT'])].groupby(['type', 'isFraud']):
    vc = grp['pair_cnt'].clip(upper=5).value_counts().sort_index().to_dict()
    print(f"  type={t:8s} isFraud={f}: total={len(grp):6d}, pair_cnt(1..5+)={vc}")

print("\norig_n_total <= 10 vs > 10 by (type, isFraud):")
for (t, f), grp in train[train['type'].isin(['PAYMENT', 'TRANSFER', 'CASH_OUT'])].groupby(['type', 'isFraud']):
    le10 = (grp['orig_n_total'] <= 10).sum()
    dest_le10 = (grp['dest_n_total'] <= 10).sum()
    dest_pure = (grp['dest_n_orig'] == 0).sum()
    print(f"  type={t:8s} isFraud={f}: total={len(grp):6d} | orig_le10={le10:5d} | dest_le10={dest_le10:5d} | dest_pure_merch_agent={dest_pure:6d}")

print("\n=== 2. EXAMINE CASH_OUT FRAUDS WHERE orig_n_total > 10 ===")
co_reg = train[(train['type'] == 'CASH_OUT') & (train['isFraud'] == 1) & (train['orig_n_total'] > 10)]
print("CASH_OUT frauds with orig_n_total > 10:", len(co_reg), "unique orig:", co_reg['nameOrig'].nunique())
for acct in co_reg['nameOrig'].unique()[:8]:
    hist = train[(train['nameOrig'] == acct) | (train['nameDest'] == acct)].sort_values('step')
    f_steps = hist.loc[hist['isFraud'] == 1, 'step']
    legit = hist[hist['isFraud'] == 0]
    legit_orig = legit[legit['nameOrig'] == acct]
    print(f"\nAccount {acct}: total_30d={accts.loc[acct, 'n_total']}, train_tx={len(hist)}, frauds={hist['isFraud'].sum()}")
    print(f"  legit orig types={legit_orig['type'].value_counts().to_dict()}, amt med={legit_orig['amount'].median():.2f} max={legit_orig['amount'].max():.2f}, hours={sorted(legit_orig['step'].mod(24).unique().tolist())}")
    for fs in sorted(f_steps.unique()):
        w = hist[(hist['step'] >= fs - 6) & (hist['step'] <= fs + 6)]
        print(w[['id', 'step', 'type', 'amount', 'nameOrig', 'nameDest', 'pair_cnt', 'orig_n_total', 'dest_n_total', 'isFraud']].to_string())
        break

print("\n=== 3. EXAMINE TRANSFER FRAUDS WHERE orig_n_total > 10 AND dest_n_total > 10 ===")
tr_reg = train[(train['type'] == 'TRANSFER') & (train['isFraud'] == 1) & (train['orig_n_total'] > 10) & (train['dest_n_total'] > 10)]
print("TRANSFER frauds with BOTH orig_n_total > 10 & dest_n_total > 10:", len(tr_reg))
for idx, row in tr_reg.head(10).iterrows():
    acct = row['nameOrig']
    dest = row['nameDest']
    fs = row['step']
    print(f"\nRow step={fs} amt={row['amount']} {acct} -> {dest} (pair_cnt={row['pair_cnt']}):")
    w_orig = train[((train['nameOrig'] == acct) | (train['nameDest'] == acct)) & (train['step'].between(fs-6, fs+6))].sort_values('step')
    w_dest = train[((train['nameOrig'] == dest) | (train['nameDest'] == dest)) & (train['step'].between(fs-6, fs+6))].sort_values('step')
    print("  Orig window:")
    print(w_orig[['step', 'type', 'amount', 'nameOrig', 'nameDest', 'pair_cnt', 'isFraud']].to_string())
    print("  Dest window:")
    print(w_dest[['step', 'type', 'amount', 'nameOrig', 'nameDest', 'pair_cnt', 'isFraud']].to_string())

print("\n=== 4. EXAMINE PAYMENT FRAUDS: ARE ANY NOT IN BURSTS? ===")
pay_f = train[(train['type'] == 'PAYMENT') & (train['isFraud'] == 1)]
# Count how many PAYMENTs each orig makes within [step-3, step+3]
pay_only = train[train['type'] == 'PAYMENT'].sort_values(['nameOrig', 'step'])
# quick check per orig-episode
orig_pay_f_cnt = pay_f.groupby('nameOrig').size()
print("Min/Max fraud PAYMENTs per fraud PAYMENT orig in train:", orig_pay_f_cnt.min(), orig_pay_f_cnt.max())
print("Value counts of fraud PAYMENT count per orig:")
print(orig_pay_f_cnt.value_counts().sort_index().to_dict())

print("\n=== 5. EXAMINE LEGITIMATE LOOK-ALIKES! ===")
# A) Legit accounts with orig_n_total <= 10 or dest_n_total <= 10!
legit_low_orig = train[(train['isFraud'] == 0) & (train['orig_n_total'] <= 10)]
legit_low_dest = train[(train['isFraud'] == 0) & (train['dest_n_total'] <= 10)]
print("Legit rows with orig_n_total <= 10:", len(legit_low_orig))
if len(legit_low_orig) > 0:
    print(legit_low_orig.head(20).to_string())
print("Legit rows with dest_n_total <= 10:", len(legit_low_dest))
if len(legit_low_dest) > 0:
    print(legit_low_dest.head(20).to_string())

# B) High velocity legitimate PAYMENT bursts (>= 5 payments in 3 hours by same orig)
pay_step_cnt = train[train['type'] == 'PAYMENT'].groupby(['nameOrig', 'step']).agg(
    n=('isFraud', 'count'), f=('isFraud', 'sum'), amt_med=('amount', 'median'), amt_min=('amount', 'min'), amt_max=('amount', 'max'), pair_gt1=('pair_cnt', lambda s: (s > 1).sum())
)
print("\nHigh velocity PAYMENT in single step (n >= 4) where f == 0 (Shopping sprees!):")
sprees = pay_step_cnt[(pay_step_cnt['n'] >= 4) & (pay_step_cnt['f'] == 0)]
print("Count of legit single-step PAYMENT bursts (n>=4):", len(sprees))
print(sprees.head(15).to_string())
print("\nCompare with fraud single-step PAYMENT bursts (n >= 4, f > 0):")
f_bursts = pay_step_cnt[(pay_step_cnt['n'] >= 4) & (pay_step_cnt['f'] > 0)]
print("Count of fraud single-step PAYMENT bursts (n>=4):", len(f_bursts))
print(f_bursts.head(15).to_string())

# C) High velocity legitimate TRANSFER bursts (n >= 3 in single step by same orig, f == 0 -> Payroll runs!)
tr_step_cnt = train[train['type'] == 'TRANSFER'].groupby(['nameOrig', 'step']).agg(
    n=('isFraud', 'count'), f=('isFraud', 'sum'), amt_med=('amount', 'median'), amt_std=('amount', 'std'), pair_gt1=('pair_cnt', lambda s: (s > 1).sum()), dest_le10=('dest_n_total', lambda s: (s <= 10).sum())
)
print("\nLegit single-step TRANSFER bursts (n >= 3, f == 0 -> Payroll runs!):")
payrolls = tr_step_cnt[(tr_step_cnt['n'] >= 3) & (tr_step_cnt['f'] == 0)]
print("Count of legit single-step TRANSFER bursts (n>=3):", len(payrolls))
print(payrolls.head(15).to_string())
print("\nFraud single-step TRANSFER bursts (n >= 3, f > 0 -> Structuring / Ring!):")
f_tr_bursts = tr_step_cnt[(tr_step_cnt['n'] >= 3) & (tr_step_cnt['f'] > 0)]
print("Count of fraud single-step TRANSFER bursts (n>=3):", len(f_tr_bursts))
print(f_tr_bursts.head(15).to_string())
