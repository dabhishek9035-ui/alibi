import numpy as np
import pandas as pd
import polars as pl

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
train = pd.read_csv(f"{DATA_DIR}/train.csv")
X_v2 = pl.read_parquet(f"{DATA_DIR}/features_v2.parquet").to_pandas().iloc[:len(train)]

co_mask = (train['type'] == 'CASH_OUT').values
co_df = X_v2.loc[co_mask].copy()
co_df['isFraud'] = train.loc[co_mask, 'isFraud'].values
co_df['step'] = train.loc[co_mask, 'step'].values
co_df['nameOrig'] = train.loc[co_mask, 'nameOrig'].values
co_df['nameDest'] = train.loc[co_mask, 'nameDest'].values

# Isolate SOLO ATO CASH_OUT frauds (isFraud==1, pt_bwd_ratio < 0, w6_orig_ntr == 0)
solo_f = co_df[(co_df['isFraud'] == 1) & (co_df['pt_bwd_ratio'] < 0) & (co_df['w6_orig_ntr'] == 0) & (co_df['orig_n_total'] > 6)]
solo_l = co_df[(co_df['isFraud'] == 0) & (co_df['pt_bwd_ratio'] < 0) & (co_df['is_new_pair_24h'] == 1)]

print(f"Total SOLO ATO CASH_OUT frauds: {len(solo_f)} vs Legit new-pair non-PT CASH_OUTs: {len(solo_l)}")

check_cols = [
    'amount', 'amt_to_clean_med', 'amt_to_clean_mod_med', 'amt_to_clean_mod_max_loo',
    'amt_to_ot_loo_max', 'log_amt_z_clean', 'log_amt_z_orig_type',
    'orig_type_loyalty', 'orig_mod_loyalty', 'orig_hour_circ_dist', 'orig_min_dist_clean_h',
    'clean_h_pm1_frac', 'dt_prev_orig', 'dt_next_orig', 'b24_orig_amt', 'b24_net_out_minus_ci',
    'w1_orig_nco', 'w3_orig_nco', 'w6_orig_co'
]
comp = pd.DataFrame({
    'Fraud_q10': solo_f[check_cols].quantile(0.10),
    'Fraud_med': solo_f[check_cols].median(),
    'Fraud_q90': solo_f[check_cols].quantile(0.90),
    'Legit_q10': solo_l[check_cols].quantile(0.10),
    'Legit_med': solo_l[check_cols].median(),
    'Legit_q90': solo_l[check_cols].quantile(0.90),
})
print(comp.round(3).to_string())

# Check: in `solo_l`, how many rows have BOTH amt_to_clean_mod_med > 2.5 AND orig_mod_loyalty > 0.75?!
cond = (co_df['pt_bwd_ratio'] < 0) & (co_df['is_new_pair_24h'] == 1) & (co_df['amt_to_clean_mod_med'] > 2.5) & (co_df['orig_mod_loyalty'] >= 0.75)
print("\nRows with new_pair & amt_to_clean_mod_med > 2.5 & orig_mod_loyalty >= 0.75:")
print(co_df.loc[cond, 'isFraud'].value_counts().to_dict())

# Wait: check PURE CASH_OUT (excluding CASH_IN!) baseline for 26345649, 21934554, 80091469, 82794473!
full = pd.concat([train.assign(is_test=0), pd.read_csv(f"{DATA_DIR}/test.csv").assign(isFraud=-1, is_test=1)], ignore_index=True)
for ridx in [299796, 15011, 755571, 323349, 209611, 199101]:
    acct = train.loc[ridx, 'nameOrig']
    amt = train.loc[ridx, 'amount']
    st = train.loc[ridx, 'step']
    h_co = full[(full['nameOrig'] == acct) & (full['type'] == 'CASH_OUT') & (full['step'] != st)]
    h_all = full[(full['nameOrig'] == acct) & (full['step'] != st)]
    print(f"\nRow {ridx} acct={acct} step={st} (hr={st%24}) amt={amt}:")
    print(f"  Other CASH_OUTs (n={len(h_co)}): amts={sorted(h_co['amount'].round(1).tolist())}, hrs={sorted((h_co['step']%24).unique().tolist())}")
    print(f"  All other orig tx (n={len(h_all)}): max_amt={h_all['amount'].max():.2f}, q95={h_all['amount'].quantile(0.95):.2f}, hrs={sorted((h_all['step']%24).unique().tolist())}")
