import numpy as np
import pandas as pd
import polars as pl

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"

train = pd.read_csv(f"{DATA_DIR}/train.csv")
oof = np.load(f"{OUT_DIR}/oof_lgb_v1.npy")
X_tr = pl.read_parquet(f"{DATA_DIR}/features_v1.parquet").to_pandas().iloc[:len(train)]

# Compare the 24 pass-through CASH_OUT FNs vs 20 CASH_OUT FPs!
fn_pt = train[(train['isFraud'] == 1) & (train['type'] == 'CASH_OUT') & (oof < 0.05) & (X_tr['pt_bwd_ratio'].values > 0.75)].copy()
fp_co = train[(train['isFraud'] == 0) & (train['type'] == 'CASH_OUT') & (oof > 0.50)].copy()

cols = ['m1_bwd_ratio', 'm1_bwd_dt', 'm1_bwd_bn', 'pt_bwd_ratio', 'pt_bwd_dt', 'pt_bwd_both_new',
        'orig_mule_pt_cnt', 'orig_mule_pt_rate', 'amt_to_clean_med', 'amt_to_orig_type_med',
        'orig_type_loyalty', 'chain_total_hops', 'chain_max_mule']

print("=== MEAN / MEDIAN OF FEATURES ON 24 PT-CASH_OUT FNs vs 20 CASH_OUT FPs ===")
comp = pd.DataFrame({
    'FN_med': X_tr.loc[fn_pt.index, cols].median(),
    'FP_med': X_tr.loc[fp_co.index, cols].median(),
    'FN_mean': X_tr.loc[fn_pt.index, cols].mean(),
    'FP_mean': X_tr.loc[fp_co.index, cols].mean(),
})
print(comp.round(3).to_string())

# Now trace the ACTUAL incoming TRANSFER row for each of those 24 FN CASH_OUTs and 20 FP CASH_OUTs!
# Check what `oof` predicted on the INCOMING TRANSFER leg (`in_tx`)!!
tr_in = train[train['type'] == 'TRANSFER'][['step', 'amount', 'nameOrig', 'nameDest', 'isFraud']].copy()
tr_in['in_oof'] = oof[tr_in.index]
tr_in['in_idx'] = tr_in.index

def attach_in_leg(sub_df, label):
    m = sub_df.reset_index().rename(columns={'index': 'out_idx'}).merge(
        tr_in, left_on='nameOrig', right_on='nameDest', suffixes=('', '_in')
    )
    m['dt'] = m['step'] - m['step_in']
    m['rat'] = m['amount'] / m['amount_in']
    m = m[(m['dt'].between(0, 48)) & (m['rat'].between(0.75, 1.03))].sort_values('dt').drop_duplicates('out_idx')
    m['out_oof'] = oof[m['out_idx'].values]
    print(f"\n--- {label} (matched={len(m)}) ---")
    print(m[['out_idx', 'step_in', 'step', 'dt', 'rat', 'nameOrig_in', 'nameOrig', 'amount_in', 'amount', 'isFraud_in', 'isFraud', 'in_oof', 'out_oof']].to_string())

attach_in_leg(fn_pt, "24 PASS-THROUGH CASH_OUT FNs")
attach_in_leg(fp_co, "20 PASS-THROUGH CASH_OUT FPs")
