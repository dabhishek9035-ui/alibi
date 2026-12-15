import pandas as pd
import numpy as np

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
train = pd.read_csv(f"{DATA_DIR}/train.csv")
test = pd.read_csv(f"{DATA_DIR}/test.csv")
full = pd.concat([train.assign(is_test=0), test.assign(isFraud=-1, is_test=1)], ignore_index=True)

# 1. Account total counts across 30 days
orig_cnt = full['nameOrig'].value_counts()
dest_cnt = full['nameDest'].value_counts()
accts = pd.DataFrame(index=sorted(list(set(full['nameOrig']) | set(full['nameDest']))))
accts['n_orig'] = orig_cnt.reindex(accts.index, fill_value=0)
accts['n_dest'] = dest_cnt.reindex(accts.index, fill_value=0)
accts['n_total'] = accts['n_orig'] + accts['n_dest']

train['orig_tot'] = train['nameOrig'].map(accts['n_total'])
train['dest_tot'] = train['nameDest'].map(accts['n_total'])
train['dest_orig_cnt'] = train['nameDest'].map(accts['n_orig'])
pair_cnt = full.groupby(['nameOrig', 'nameDest']).size()
train['pair_cnt'] = train.set_index(['nameOrig', 'nameDest']).index.map(pair_cnt)

# 2. Check pass-through links on FULL (unlabeled)
tr_in = full[full['type'] == 'TRANSFER'][['step', 'amount', 'nameOrig', 'nameDest']].reset_index().rename(
    columns={'index': 'in_idx', 'step': 'in_step', 'amount': 'in_amt', 'nameOrig': 'sender', 'nameDest': 'acct'}
)
out_tx = full[full['type'].isin(['TRANSFER', 'CASH_OUT'])][['step', 'type', 'amount', 'nameOrig', 'nameDest']].reset_index().rename(
    columns={'index': 'out_idx', 'step': 'out_step', 'type': 'out_type', 'amount': 'out_amt', 'nameOrig': 'acct', 'nameDest': 'receiver'}
)
m = tr_in.merge(out_tx, on='acct')
m['dt'] = m['out_step'] - m['in_step']
m['ratio'] = m['out_amt'] / m['in_amt']
# Strict pass-through: dt in 0..8, ratio in 0.88..1.00
pt_strict = m[(m['dt'] >= 0) & (m['dt'] <= 8) & (m['ratio'] >= 0.88) & (m['ratio'] <= 1.00)]
pt_in_set = set(pt_strict['in_idx'])
pt_out_set = set(pt_strict['out_idx'])

train['is_pt_in'] = train.index.isin(pt_in_set)
train['is_pt_out'] = train.index.isin(pt_out_set)

# 3. Check PAYMENT bursts (count of PAYMENT by same orig in [step-3, step+3])
pay_sub = full[full['type'] == 'PAYMENT'][['step', 'nameOrig', 'amount']].copy()
pay_step = pay_sub.groupby(['nameOrig', 'step']).size().reset_index(name='cnt')
# map rolling [-3, +3] step sum
grid = pay_step.merge(pay_step, on='nameOrig', suffixes=('', '_2'))
grid = grid[(grid['step_2'] - grid['step']).abs() <= 3]
win_pay = grid.groupby(['nameOrig', 'step'])['cnt_2'].sum()
train['pay_win7'] = train.set_index(['nameOrig', 'step']).index.map(win_pay).fillna(0)

# 4. Categorize ALL 4,797 frauds in train!
f = train[train['isFraud'] == 1].copy()
cat = pd.Series('UNEXPLAINED', index=f.index)
cat[f['type'] == 'PAYMENT'] = '1_PAYMENT_BURST'
cat[(cat == 'UNEXPLAINED') & ((f['orig_tot'] <= 6) | (f['dest_tot'] <= 6))] = '2_EPHEMERAL_MULE_LE6'
cat[(cat == 'UNEXPLAINED') & (f['is_pt_in'] | f['is_pt_out'])] = '3_PASSTHROUGH_88_100'

# Check TRANSFER bursts (count of TRANSFER by same orig in [step-6, step+6])
tr_sub = full[full['type'] == 'TRANSFER'][['step', 'nameOrig']].copy()
tr_step = tr_sub.groupby(['nameOrig', 'step']).size().reset_index(name='cnt')
g2 = tr_step.merge(tr_step, on='nameOrig', suffixes=('', '_2'))
g2 = g2[(g2['step_2'] - grid_s if False else (g2['step_2'] - g2['step']).abs() <= 12)]
win_tr = g2.groupby(['nameOrig', 'step'])['cnt_2'].sum()
train['tr_win25'] = train.set_index(['nameOrig', 'step']).index.map(win_tr).fillna(0)
f['tr_win25'] = train.loc[f.index, 'tr_win25']
cat[(cat == 'UNEXPLAINED') & (f['type'] == 'TRANSFER') & (f['tr_win25'] >= 3)] = '4_TRANSFER_BURST_STRUCTURING'

print("=== TAXONOMY OF ALL 4,797 FRAUDS IN TRAIN ===")
print(cat.value_counts())

unexp = train.loc[cat[cat == 'UNEXPLAINED'].index].copy()
print("\n=== INSPECT REMAINING 'UNEXPLAINED' FRAUDS ===")
print("Remaining count:", len(unexp))
print("By type:", unexp['type'].value_counts().to_dict())
print("Pair cnt value counts:", unexp['pair_cnt'].value_counts().to_dict())

# Compute personal baseline per account across full (median amount, max amount, active hours)
orig_stats = full.groupby('nameOrig')['amount'].agg(orig_med='median', orig_mean='mean', orig_std='std', orig_q90=lambda x: np.quantile(x, 0.90))
unexp = unexp.join(orig_stats, on='nameOrig')
unexp['amt_to_med'] = unexp['amount'] / unexp['orig_med']
print("Remaining frauds amt / orig_med quantiles:", np.quantile(unexp['amt_to_med'], [0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]).round(2))

# Check hour deviation for remaining frauds!
full['hour'] = full['step'] % 24
# circular mean hour per orig
full['sin_h'] = np.sin(2 * np.pi * full['hour'] / 24.0)
full['cos_h'] = np.cos(2 * np.pi * full['hour'] / 24.0)
h_stats = full.groupby('nameOrig')[['sin_h', 'cos_h']].mean()
h_stats['mean_angle'] = np.arctan2(h_stats['sin_h'], h_stats['cos_h'])
unexp['hour'] = unexp['step'] % 24
unexp['angle'] = 2 * np.pi * unexp['hour'] / 24.0
unexp['mean_angle'] = unexp['nameOrig'].map(h_stats['mean_angle'])
diff = np.abs(unexp['angle'] - unexp['mean_angle'])
diff = np.minimum(diff, 2 * np.pi - diff) * 24.0 / (2 * np.pi)
unexp['hour_dist'] = diff
print("Remaining frauds circular hour distance quantiles:", np.quantile(unexp['hour_dist'], [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]).round(2))

# Compare with LEGIT TRANSFER + CASH_OUT!
legit_tc = train[(train['isFraud'] == 0) & (train['type'].isin(['TRANSFER', 'CASH_OUT']))].copy()
legit_tc = legit_tc.join(orig_stats, on='nameOrig')
legit_tc['amt_to_med'] = legit_tc['amount'] / legit_tc['orig_med']
legit_tc['hour'] = legit_tc['step'] % 24
legit_tc['angle'] = 2 * np.pi * legit_tc['hour'] / 24.0
legit_tc['mean_angle'] = legit_tc['nameOrig'].map(h_stats['mean_angle'])
ldiff = np.abs(legit_tc['angle'] - legit_tc['mean_angle'])
legit_tc['hour_dist'] = np.minimum(ldiff, 2 * np.pi - ldiff) * 24.0 / (2 * np.pi)
print("Legit TRANSFER/CASH_OUT amt / orig_med quantiles:", np.quantile(legit_tc['amt_to_med'], [0, 0.05, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]).round(2))
print("Legit TRANSFER/CASH_OUT circular hour distance quantiles:", np.quantile(legit_tc['hour_dist'], [0, 0.05, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]).round(2))

print("\nPrint 25 rows of remaining frauds WHERE amt_to_med < 3.0:")
subtle = unexp[unexp['amt_to_med'] < 3.0]
print("Count of remaining frauds with amt_to_med < 3.0:", len(subtle))
print(subtle[['step', 'hour', 'type', 'amount', 'orig_med', 'amt_to_med', 'hour_dist', 'nameOrig', 'nameDest', 'pair_cnt', 'orig_tot', 'dest_tot']].head(30).to_string())
