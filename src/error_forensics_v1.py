import pandas as pd
import numpy as np

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
train = pd.read_csv(f"{DATA_DIR}/train.csv")
test = pd.read_csv(f"{DATA_DIR}/test.csv")
full = pd.concat([train.assign(is_test=0), test.assign(isFraud=-1, is_test=1)], ignore_index=True)

pair_cnt = full.groupby(['nameOrig', 'nameDest']).size()
train['p_dir'] = train.set_index(['nameOrig', 'nameDest']).index.map(pair_cnt)

def show_acct(acct, focus_step, title, rad=18):
    h = train[(train['nameOrig'] == acct) | (train['nameDest'] == acct)].sort_values('step')
    print(f"\n================ {title}: acct={acct} around step={focus_step} (train tx={len(h)}, frauds={h['isFraud'].sum()}) ================")
    print("Types as orig:", h[h['nameOrig']==acct]['type'].value_counts().to_dict(),
          "| as dest:", h[h['nameDest']==acct]['type'].value_counts().to_dict())
    print(h[h['step'].between(focus_step - rad, focus_step + rad)][['id', 'step', 'type', 'amount', 'nameOrig', 'nameDest', 'p_dir', 'isFraud']].to_string())

# 1. FALSE POSITIVES
show_acct(91782000, 150, "FP LEGIT PASS-THROUGH 1", rad=30)
show_acct(11689246, 24, "FP LEGIT PASS-THROUGH 2", rad=30)
show_acct(23905539, 478, "FP ON REUSED MULE 23905539", rad=20)
show_acct(85160654, 392, "FP TRANSFER 85160654", rad=20)
show_acct(69752690, 59, "FP PAYMENT 69752690", rad=10)
show_acct(59081180, 293, "FP PAYMENT 59081180", rad=10)

# 2. FALSE NEGATIVES
show_acct(26345649, 197, "FN CASH_OUT 1 (pred=0.000015)", rad=30)
show_acct(78307107, 299, "FN CASH_OUT 2 (pred=0.000022, pair_cnt=4!)", rad=30)
show_acct(74206593, 169, "FN CASH_OUT 3 (pred=0.000122, m1_bwd=0.984!)", rad=20)
show_acct(17226407, 39, "FN MULE 17226407 (step 39 & 68)", rad=35)
