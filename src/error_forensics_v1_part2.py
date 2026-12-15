import pandas as pd

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
train = pd.read_csv(f"{DATA_DIR}/train.csv")
test = pd.read_csv(f"{DATA_DIR}/test.csv")
full = pd.concat([train.assign(is_test=0), test.assign(isFraud=-1, is_test=1)], ignore_index=True)
pair_cnt = full.groupby(['nameOrig', 'nameDest']).size()
train['p_dir'] = train.set_index(['nameOrig', 'nameDest']).index.map(pair_cnt)

print("=== COMPARE UPSTREAM SENDERS OF LEGIT PASS-THROUGHS VS FRAUD PASS-THROUGHS ===")
for acct, st, tag in [
    (85739058, 147, "LEGIT SENDER -> 91782000"),
    (61688203, 21,  "LEGIT SENDER -> 11689246"),
    (78203792, 478, "LEGIT SENDER -> 23905539"),
    (21518289, 168, "FRAUD SENDER -> 74206593"),
    (70251304, 36,  "FRAUD SENDER -> 17226407"),
    (33928554, 48,  "FRAUD SENDER -> 17226407 (8093)"),
]:
    h = train[(train['nameOrig'] == acct) | (train['nameDest'] == acct)].sort_values('step')
    legit_o = h[(h['isFraud']==0) & (h['nameOrig']==acct)]
    hrs = sorted((legit_o['step'] % 24).unique().tolist())
    med = legit_o['amount'].median() if len(legit_o) else -1
    print(f"\n--- {tag}: acct={acct} step={st} (hour={st%24}) | legit orig hrs={hrs}, med={med:.2f} ---")
    print(h[h['step'].between(st-15, st+15)][['step', 'type', 'amount', 'nameOrig', 'nameDest', 'p_dir', 'isFraud']].to_string())

print("\n=== INSPECT FP PAYMENT 69752690 (step 59) ===")
h69 = train[(train['nameOrig'] == 69752690) | (train['nameDest'] == 69752690)].sort_values('step')
print(h69[h69['step'].between(50, 70)][['step', 'type', 'amount', 'nameOrig', 'nameDest', 'p_dir', 'isFraud']].to_string())

print("\n=== INSPECT FN CASH_OUT 26345649 (step 197, hour=5) & 78307107 (step 299, hour=11) ===")
for acct, st in [(26345649, 197), (78307107, 299)]:
    h = train[(train['nameOrig'] == acct) | (train['nameDest'] == acct)].sort_values('step')
    legit_o = h[(h['isFraud']==0) & (h['nameOrig']==acct)]
    print(f"\nacct={acct} step={st} (hour={st%24}): legit orig hours={sorted((legit_o['step']%24).unique().tolist())}, legit amts med/max={legit_o['amount'].median():.2f}/{legit_o['amount'].max():.2f}")
    print(h[['step', 'type', 'amount', 'nameOrig', 'nameDest', 'p_dir', 'isFraud']].to_string())
