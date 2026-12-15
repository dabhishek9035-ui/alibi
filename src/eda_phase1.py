import pandas as pd
import numpy as np

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"

train = pd.read_csv(f"{DATA_DIR}/train.csv")
test = pd.read_csv(f"{DATA_DIR}/test.csv")
sub = pd.read_csv(f"{DATA_DIR}/sample_submission.csv")

print("=== SHAPES ===")
print("train:", train.shape)
print("test:", test.shape)
print("sub:", sub.shape)
print("total rows:", len(train) + len(test))

print("\n=== MISSING & DTYPES ===")
print(train.dtypes)
print("train nulls:", train.isnull().sum().to_dict())
print("test nulls:", test.isnull().sum().to_dict())

print("\n=== ID ANALYSIS ===")
print("train id min/max/nunique:", train['id'].min(), train['id'].max(), train['id'].nunique())
print("test id min/max/nunique:", test['id'].min(), test['id'].max(), test['id'].nunique())
print("test id equals index?:", (test['id'] == np.arange(len(test))).all())
print("train id overlap with test id:", len(set(train['id']).intersection(set(test['id']))))
print("train Fraud id quantiles:", np.quantile(train.loc[train['isFraud']==1, 'id'], [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]))
print("train Legit id quantiles:", np.quantile(train.loc[train['isFraud']==0, 'id'], [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]))

print("\n=== STEP ANALYSIS ===")
print("train step min/max/nunique:", train['step'].min(), train['step'].max(), train['step'].nunique())
print("test step min/max/nunique:", test['step'].min(), test['step'].max(), test['step'].nunique())
print("train is step monotonic non-decreasing?:", train['step'].is_monotonic_increasing)
print("test first 20 steps:", test['step'].head(20).tolist())
print("overall fraud rate:", train['isFraud'].mean(), "count:", train['isFraud'].sum())

print("\n=== TYPE ANALYSIS ===")
print("Train type vs isFraud:")
print(train.groupby('type')['isFraud'].agg(['count', 'sum', 'mean']))
print("\nTest type counts:")
print(test['type'].value_counts())

print("\n=== AMOUNT ANALYSIS ===")
for lbl, grp in train.groupby('isFraud'):
    print(f"isFraud={lbl} amount quantiles:", np.quantile(grp['amount'], [0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]).round(2))
print("Test amount quantiles:", np.quantile(test['amount'], [0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]).round(2))

print("\n=== ACCOUNT ID (nameOrig / nameDest) ANALYSIS ===")
print("train nameOrig min/max/nunique:", train['nameOrig'].min(), train['nameOrig'].max(), train['nameOrig'].nunique())
print("train nameDest min/max/nunique:", train['nameDest'].min(), train['nameDest'].max(), train['nameDest'].nunique())
print("test nameOrig min/max/nunique:", test['nameOrig'].min(), test['nameOrig'].max(), test['nameOrig'].nunique())
print("test nameDest min/max/nunique:", test['nameDest'].min(), test['nameDest'].max(), test['nameDest'].nunique())

orig_train = set(train['nameOrig'])
dest_train = set(train['nameDest'])
orig_test = set(test['nameOrig'])
dest_test = set(test['nameDest'])
all_train_accts = orig_train | dest_train
all_test_accts = orig_test | dest_test

print("Overlap orig_test in orig_train:", len(orig_test & orig_train), "/", len(orig_test))
print("Overlap dest_test in dest_train:", len(dest_test & dest_train), "/", len(dest_test))
print("Overlap all_test in all_train:", len(all_test_accts & all_train_accts), "/", len(all_test_accts))
print("Overlap orig_train & dest_train:", len(orig_train & dest_train))

fraud_orig = set(train.loc[train['isFraud']==1, 'nameOrig'])
fraud_dest = set(train.loc[train['isFraud']==1, 'nameDest'])
print("Fraud unique nameOrig:", len(fraud_orig), "Fraud unique nameDest:", len(fraud_dest))
print("Fraud orig appearing in test orig:", len(fraud_orig & orig_test), "in test dest:", len(fraud_orig & dest_test))
print("Fraud dest appearing in test orig:", len(fraud_dest & orig_test), "in test dest:", len(fraud_dest & dest_test))

for col in ['nameOrig', 'nameDest']:
    print(f"\n{col} quantiles by isFraud:")
    for lbl, grp in train.groupby('isFraud'):
        print(f"  isFraud={lbl}:", np.quantile(grp[col], [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]).astype(np.int64))
