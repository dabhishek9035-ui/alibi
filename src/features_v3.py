import time
import numpy as np
import pandas as pd
import polars as pl

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"


def build_v3_base():
    t0 = time.time()
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    test = pd.read_csv(f"{DATA_DIR}/test.csv")
    n_tr = len(train)
    n_te = len(test)
    n_all = n_tr + n_te

    full = pd.concat([
        train[['step', 'type', 'amount', 'nameOrig', 'nameDest']],
        test[['step', 'type', 'amount', 'nameOrig', 'nameDest']]
    ], ignore_index=True)

    X_v2 = pl.read_parquet(f"{DATA_DIR}/features_v2.parquet").to_pandas()

    steps = full['step'].values.astype(np.int64)
    origs = full['nameOrig'].values.astype(np.int64)
    dests = full['nameDest'].values.astype(np.int64)
    amts = full['amount'].values.astype(np.float64)
    hours = (steps % 24).astype(np.int8)
    type_ids = X_v2['type_id'].values.astype(np.int8)
    modality = X_v2['modality'].values.astype(np.int8)
    pspan = X_v2['pair_undir_span'].values
    is_new_pair = (pspan <= 24).astype(np.int32)
    is_clean = ((type_ids >= 3) | (pspan > 24)).astype(np.int32)

    df_tmp = pd.DataFrame({
        'orig': origs, 'type_id': type_ids, 'modality': modality,
        'is_rep': (pspan > 24).astype(np.int32),
    })

    ot_grp = df_tmp.groupby(['orig', 'type_id'])['is_rep'].agg(['count', 'sum'])
    om_grp = df_tmp.groupby(['orig', 'modality'])['is_rep'].agg(['count', 'sum'])

    ot_idx = pd.MultiIndex.from_arrays([origs, type_ids])
    om_idx = pd.MultiIndex.from_arrays([origs, modality])

    ot_cnt = ot_grp['count'].reindex(ot_idx).values
    ot_rep_sum = ot_grp['sum'].reindex(ot_idx).values
    ot_cnt_loo = np.maximum(ot_cnt - 1, 0)
    orig_type_loyalty_loo = np.where(
        ot_cnt_loo > 0, (ot_rep_sum - (pspan > 24).astype(np.int32)) / np.maximum(ot_cnt_loo, 1), -1.0
    ).astype(np.float32)

    om_cnt = om_grp['count'].reindex(om_idx).values
    om_rep_sum = om_grp['sum'].reindex(om_idx).values
    om_cnt_loo = np.maximum(om_cnt - 1, 0)
    orig_mod_loyalty_loo = np.where(
        om_cnt_loo > 0, (om_rep_sum - (pspan > 24).astype(np.int32)) / np.maximum(om_cnt_loo, 1), -1.0
    ).astype(np.float32)

    # Pure (nameOrig, type_id) Clean-Only (pair_undir_span > 24) LOO Median & Max!
    pl_clean_ot = pl.DataFrame({
        'orig': origs[pspan > 24],
        'type_id': type_ids[pspan > 24],
        'amount': amts[pspan > 24],
    }).group_by(['orig', 'type_id']).agg([
        pl.len().alias('cot_n'),
        pl.col('amount').median().alias('cot_med'),
        pl.col('amount').top_k(2).alias('cot_top2'),
    ]).with_columns([
        pl.col('cot_top2').list.get(0, null_on_oob=True).alias('cot_max1'),
        pl.col('cot_top2').list.get(1, null_on_oob=True).alias('cot_max2'),
    ]).drop('cot_top2')

    pl_join_cot = pl.DataFrame({'orig': origs, 'type_id': type_ids, 'rid': np.arange(n_all, dtype=np.int32)}).join(
        pl_clean_ot, on=['orig', 'type_id'], how='left'
    ).sort('rid')

    cot_n = pl_join_cot['cot_n'].fill_null(0).to_numpy()
    cot_med = pl_join_cot['cot_med'].fill_null(-1.0).to_numpy()
    cot_m1 = pl_join_cot['cot_max1'].fill_null(-1.0).to_numpy()
    cot_m2 = pl_join_cot['cot_max2'].fill_null(-1.0).to_numpy()
    cot_m2 = np.where(cot_m2 < 0, cot_m1, cot_m2)

    is_rep_arr = (pspan > 24).astype(np.int32)
    cot_n_loo = np.maximum(cot_n - is_rep_arr, 0).astype(np.float32)
    cot_max_loo = np.where((is_rep_arr == 1) & (np.abs(amts - cot_m1) < 1e-6), cot_m2, cot_m1)
    amt_to_cot_med = np.where(cot_med > 0, amts / (cot_med + 1e-5), X_v2['amt_to_orig_type_med'].values).astype(np.float32)
    amt_to_cot_max_loo = np.where(cot_max_loo > 0, amts / (cot_max_loo + 1e-5), X_v2['amt_to_ot_loo_max'].values).astype(np.float32)

    # Exact Type-Specific Clean Hour Support Distance (0..12h)
    ot_keys_all = origs * 10 + type_ids
    uniq_ot = np.unique(ot_keys_all)
    ot_map = pd.Series(np.arange(len(uniq_ot), dtype=np.int32), index=uniq_ot)

    clean_ot_mask = is_clean == 1
    ot_h_df = pd.DataFrame({
        'ot_k': ot_keys_all[clean_ot_mask],
        'h': hours[clean_ot_mask]
    }).groupby(['ot_k', 'h']).size().reset_index(name='cnt')

    ot_h_mat = np.zeros((len(uniq_ot), 24), dtype=np.int32)
    ot_h_mat[ot_map.loc[ot_h_df['ot_k'].values].values, ot_h_df['h'].values] = ot_h_df['cnt'].values

    hh = np.arange(24)
    circ24 = np.minimum(np.abs(hh[:, None] - hh[None, :]), 24 - np.abs(hh[:, None] - hh[None, :])).astype(np.float32)
    act_ot = ot_h_mat > 0
    min_dist_ot_excl = np.full((len(uniq_ot), 24), 12.0, dtype=np.float32)
    for h_q in range(24):
        d = np.where(act_ot, circ24[h_q][None, :], 99.0)
        d[:, h_q] = 99.0
        md = d.min(axis=1)
        min_dist_ot_excl[:, h_q] = np.where(md <= 12.0, md, 12.0)

    row_ot_idx = ot_map.loc[ot_keys_all].values
    ot_h0_loo = ot_h_mat[row_ot_idx, hours] - is_clean
    type_min_dist_clean_h = np.where(ot_h0_loo > 0, 0.0, min_dist_ot_excl[row_ot_idx, hours]).astype(np.float32)

    clean_n_loo = np.maximum(X_v2['clean_n'].values - is_clean, 0.0)
    hour_gap_log_pval = (X_v2['orig_min_dist_clean_h'].values * np.log1p(clean_n_loo)).astype(np.float32)
    type_hour_gap_log_pval = (type_min_dist_clean_h * np.log1p(cot_n_loo)).astype(np.float32)

    # Windowed 1-to-1 Pass-Through Multiplicity within +-24h and +-48h per account!
    m1_in_bn = (X_v2['m1_fwd_bn'].values == 1).astype(np.float64)
    m1_out_bn = (X_v2['m1_bwd_bn'].values == 1).astype(np.float64)

    order_d = np.lexsort((steps, dests))
    inv_d = np.empty(n_all, dtype=np.int32)
    inv_d[order_d] = np.arange(n_all, dtype=np.int32)
    d_accts, d_steps = dests[order_d], steps[order_d]
    d_keys = d_accts * 10000 + d_steps
    cs_din = np.concatenate(([0.0], np.cumsum(m1_in_bn[order_d])))
    L_d24 = np.searchsorted(d_keys, d_accts * 10000 + (d_steps - 24), side='left')
    R_d24 = np.searchsorted(d_keys, d_accts * 10000 + (d_steps + 24), side='right')
    L_d48 = np.searchsorted(d_keys, d_accts * 10000 + (d_steps - 48), side='left')
    R_d48 = np.searchsorted(d_keys, d_accts * 10000 + (d_steps + 48), side='right')
    dest_w24_pt_cnt = (cs_din[R_d24] - cs_din[L_d24])[inv_d].astype(np.float32)
    dest_w48_pt_cnt = (cs_din[R_d48] - cs_din[L_d48])[inv_d].astype(np.float32)

    order_o = np.lexsort((steps, origs))
    inv_o = np.empty(n_all, dtype=np.int32)
    inv_o[order_o] = np.arange(n_all, dtype=np.int32)
    o_accts, o_steps = origs[order_o], steps[order_o]
    o_keys = o_accts * 10000 + o_steps
    cs_oout = np.concatenate(([0.0], np.cumsum(m1_out_bn[order_o])))
    L_o24 = np.searchsorted(o_keys, o_accts * 10000 + (o_steps - 24), side='left')
    R_o24 = np.searchsorted(o_keys, o_accts * 10000 + (o_steps + 24), side='right')
    L_o48 = np.searchsorted(o_keys, o_accts * 10000 + (o_steps - 48), side='left')
    R_o48 = np.searchsorted(o_keys, o_accts * 10000 + (o_steps + 48), side='right')
    orig_w24_pt_cnt = (cs_oout[R_o24] - cs_oout[L_o24])[inv_o].astype(np.float32)
    orig_w48_pt_cnt = (cs_oout[R_o48] - cs_oout[L_o48])[inv_o].astype(np.float32)

    ato_solo_score = (
        is_new_pair *
        np.log1p(np.maximum(X_v2['amt_to_ot_loo_max'].values, amt_to_cot_max_loo)) *
        (1.0 + np.maximum(orig_mod_loyalty_loo, 0.0)) *
        (1.0 + 0.35 * type_min_dist_clean_h + 0.15 * X_v2['orig_hour_circ_dist'].values)
    ).astype(np.float32)

    addons = pd.DataFrame({
        'orig_type_loyalty_loo': orig_type_loyalty_loo,
        'orig_mod_loyalty_loo': orig_mod_loyalty_loo,
        'loyalty_broken_strict': (is_new_pair * (orig_mod_loyalty_loo >= 0.90)).astype(np.int8),
        'cot_n_loo': cot_n_loo,
        'amt_to_cot_med': amt_to_cot_med,
        'amt_to_cot_max_loo': amt_to_cot_max_loo,
        'type_min_dist_clean_h': type_min_dist_clean_h,
        'hour_gap_log_pval': hour_gap_log_pval,
        'type_hour_gap_log_pval': type_hour_gap_log_pval,
        'dest_w24_pt_cnt': dest_w24_pt_cnt,
        'dest_w48_pt_cnt': dest_w48_pt_cnt,
        'orig_w24_pt_cnt': orig_w24_pt_cnt,
        'orig_w48_pt_cnt': orig_w48_pt_cnt,
        'ato_solo_score': ato_solo_score,
    })

    X_v3_base = pd.concat([X_v2, addons], axis=1)
    pl.from_pandas(X_v3_base).write_parquet(f"{DATA_DIR}/features_v3_base.parquet")
    print(f"Built features_v3_base.parquet: shape={X_v3_base.shape} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    build_v3_base()
