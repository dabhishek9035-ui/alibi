import pandas as pd
import numpy as np

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
train = pd.read_csv(f"{DATA_DIR}/train.csv")
test = pd.read_csv(f"{DATA_DIR}/test.csv")

print("=== 1. CHECK WHAT train.sort_values('id') IS! ===")
train_by_id = train.sort_values('id').reset_index(drop=True)
print(train_by_id.head(30).to_string())
print("\nLast 30 rows of train_by_id:")
print(train_by_id.tail(30).to_string())

print("\nWhere are isFraud==1 in train_by_id?")
fraud_by_id = train_by_id[train_by_id['isFraud'] == 1]
print(fraud_by_id.head(40).to_string())
print("\nisFraud autocorrelation in train_by_id (lag 1..10):")
for lag in range(1, 11):
    print(f"  lag {lag}: corr = {train_by_id['isFraud'].autocorr(lag=lag):.6f}")

print("\nisFraud autocorrelation in train as given (sorted by step) (lag 1..10):")
for lag in range(1, 11):
    print(f"  lag {lag}: corr = {train['isFraud'].autocorr(lag=lag):.6f}")

print("\n=== 2. CHECK WITHIN-STEP ORDER IN TRAIN ===")
step0 = train[train['step'] == 0]
print("First 25 rows of step 0:")
print(step0.head(25).to_string())
print("Last 25 rows of step 0:")
print(step0.tail(25).to_string())
for s in [0, 1, 2, 10, 50, 100]:
    sub_s = train[train['step'] == s].reset_index(drop=True)
    f_pos = sub_s.index[sub_s['isFraud'] == 1].tolist()
    print(f"step={s} len={len(sub_s)} fraud indices within step: {f_pos[:20]} (total {len(f_pos)})")

print("\n=== 3. CHECK FRAUD RATE OVER STEPS & HOURS ===")
train['hour'] = train['step'] % 24
train['day'] = train['step'] // 24
print("Fraud by hour of day:")
print(train.groupby('hour')['isFraud'].agg(['count', 'sum', 'mean']).to_string())
print("\nFraud by day (0..20):")
print(train.groupby('day')['isFraud'].agg(['count', 'sum', 'mean']).to_string())

print("\n=== 4. INSPECT COMPLETE HISTORIES OF FRAUD ACCOUNTS ===")
fraud_origs = train.loc[train['isFraud'] == 1, 'nameOrig'].unique()
print("Total unique fraud nameOrig:", len(fraud_origs))
orig_fraud_stats = train[train['nameOrig'].isin(fraud_origs)].groupby('nameOrig')['isFraud'].agg(['count', 'sum', 'mean'])
print("Distribution of fraud fraction among fraud nameOrig accounts:")
print(orig_fraud_stats['mean'].describe())
print("How many fraud nameOrig have 100% fraud?:", (orig_fraud_stats['mean'] == 1.0).sum())
print("Distribution of fraud count per fraud nameOrig:")
print(orig_fraud_stats['sum'].value_counts().head(15))

fraud_dests = train.loc[train['isFraud'] == 1, 'nameDest'].unique()
dest_fraud_stats = train[train['nameDest'].isin(fraud_dests)].groupby('nameDest')['isFraud'].agg(['count', 'sum', 'mean'])
print("\nDistribution of fraud fraction among fraud nameDest accounts:")
print(dest_fraud_stats['mean'].describe())
print("How many fraud nameDest have 100% fraud?:", (dest_fraud_stats['mean'] == 1.0).sum())
print("Distribution of total count for 100%-fraud nameDest:")
print(dest_fraud_stats.loc[dest_fraud_stats['mean'] == 1.0, 'count'].value_counts().head(15))

print("\n=== 5. SAMPLE 8 FULL ACCOUNT HISTORIES WITH FRAUD ===")
np.random.seed(42)
sample_accts = np.random.choice(fraud_origs, 8, replace=False)
for acct in sample_accts:
    print(f"\n--- Account {acct} (as Orig or Dest in train) ---")
    hist = train[(train['nameOrig'] == acct) | (train['nameDest'] == acct)].sort_values('step')
    print(f"Total txns: {len(hist)}, Frauds: {hist['isFraud'].sum()}")
    # Show all fraud rows and 5 surrounding legit rows
    f_steps = hist.loc[hist['isFraud'] == 1, 'step'].values
    min_s, max_s = f_steps.min() - 24, f_steps.max() + 24
    print("Normal summary (isFraud==0):")
    legit = hist[hist['isFraud'] == 0]
    if len(legit) > 0:
        print("  orig types:", legit[legit['nameOrig']==acct]['type'].value_counts().to_dict(),
              "hours:", sorted(legit[legit['nameOrig']==acct]['step'].mod(24).unique().tolist()),
              "amt min/med/max:", legit['amount'].min(), legit['amount'].median(), legit['amount'].max())
    print("Window around fraud:")
    print(hist[(hist['step'] >= min_s) & (hist['step'] <= max_s)][['id', 'step', 'hour', 'type', 'amount', 'nameOrig', 'nameDest', 'isFraud']].to_string())
