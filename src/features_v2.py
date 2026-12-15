import time
import numpy as np
import pandas as pd
import polars as pl

TYPE_MAP = {'PAYMENT': 0, 'TRANSFER': 1, 'CASH_OUT': 2, 'CASH_IN': 3, 'DEBIT': 4}


def _window_sums_by_key(keys: np.ndarray, accts: np.ndarray, steps: np.ndarray,
                        vals_list: list[np.ndarray], w_left: int, w_right: int) -> list[np.ndarray]:
    low_keys = accts * 10000 + (steps - w_left)
    high_keys = accts * 10000 + (steps + w_right)
    L = np.searchsorted(keys, low_keys, side='left')
    R = np.searchsorted(keys, high_keys, side='right')
    out = []
    for v in vals_list:
        cs = np.empty(len(v) + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(v, out=cs[1:])
        out.append((cs[R] - cs[L]).astype(np.float32))
    return out


def _window_max_1d(keys: np.ndarray, accts: np.ndarray, steps: np.ndarray,
                   vals: np.ndarray, w_left: int, w_right: int) -> np.ndarray:
    """Fast O(N * avg_win_len) window max; avg_win_len is ~1.5-3 rows per account!"""
    low_keys = accts * 10000 + (steps - w_left)
    high_keys = accts * 10000 + (steps + w_right)
    L = np.searchsorted(keys, low_keys, side='left')
    R = np.searchsorted(keys, high_keys, side='right')
    n = len(vals)
    res = np.zeros(n, dtype=np.float32)
    # Vectorized fast path for single-element windows (90%+ of rows!), loop only where R - L > 1
    single = (R - L) == 1
    res[single] = vals[L[single]].astype(np.float32)
    multi_idx = np.flatnonzero((R - L) > 1)
    for i in multi_idx:
        res[i] = vals[L[i]:R[i]].max()
    return res


def build_forensic_features_v2(df_full: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    t0 = time.time()
    n = len(df_full)
    df = df_full[['step', 'type', 'amount', 'nameOrig', 'nameDest']].copy()
    df['row_id'] = np.arange(n, dtype=np.int32)

    steps = df['step'].values.astype(np.int64)
    max_step = int(steps.max())
    min_step = int(steps.min())
    amts = df['amount'].values.astype(np.float64)
    log_amts = np.log1p(amts)
    type_ids = df['type'].map(TYPE_MAP).values.astype(np.int8)
    origs = df['nameOrig'].values.astype(np.int64)
    dests = df['nameDest'].values.astype(np.int64)
    hours = (steps % 24).astype(np.int8)
    days = (steps // 24).astype(np.int16)

    # Behavioural modality: 0 = Merchant (PAYMENT+DEBIT), 1 = P2P (TRANSFER), 2 = Agent (CASH_OUT+CASH_IN)
    modality = np.where((type_ids == 0) | (type_ids == 4), 0,
               np.where(type_ids == 1, 1, 2)).astype(np.int8)

    df['type_id'] = type_ids
    df['modality'] = modality
    df['log_amt'] = log_amts.astype(np.float32)
    df['hour'] = hours
    df['day'] = days
    df['u_min'] = np.minimum(origs, dests)
    df['u_max'] = np.maximum(origs, dests)

    pl_df = pl.from_pandas(df)

    # =========================================================================
    # 1. ACCOUNT TOPOLOGY & COUNTERPARTY LOYALTY
    # =========================================================================
    orig_aggs = pl_df.group_by('nameOrig').agg([
        pl.len().alias('orig_n_orig'),
        pl.col('nameDest').n_unique().alias('orig_u_dest'),
        pl.col('step').min().alias('orig_min_s'),
        pl.col('step').max().alias('orig_max_s'),
        (pl.col('type_id') == 0).sum().alias('orig_n_pay'),
        (pl.col('type_id') == 1).sum().alias('orig_n_tr'),
        (pl.col('type_id') == 2).sum().alias('orig_n_co'),
        (pl.col('type_id') == 3).sum().alias('orig_n_ci'),
        (pl.col('type_id') == 4).sum().alias('orig_n_deb'),
        pl.col('amount').median().alias('orig_amt_med_all'),
        pl.col('amount').quantile(0.25).alias('orig_amt_q25_all'),
        pl.col('amount').quantile(0.75).alias('orig_amt_q75_all'),
        pl.col('amount').quantile(0.90).alias('orig_amt_q90_all'),
        pl.col('amount').max().alias('orig_amt_max_all'),
        pl.col('log_amt').mean().alias('orig_log_mean_all'),
        pl.col('log_amt').std().fill_null(0.0).alias('orig_log_std_all'),
    ])

    dest_aggs = pl_df.group_by('nameDest').agg([
        pl.len().alias('dest_n_dest'),
        pl.col('nameOrig').n_unique().alias('dest_u_orig'),
        pl.col('step').min().alias('dest_min_s'),
        pl.col('step').max().alias('dest_max_s'),
        (pl.col('type_id') == 0).sum().alias('dest_n_pay_in'),
        (pl.col('type_id') == 1).sum().alias('dest_n_tr_in'),
        (pl.col('type_id') == 2).sum().alias('dest_n_co_in'),
        (pl.col('type_id') == 3).sum().alias('dest_n_ci_in'),
        (pl.col('type_id') == 4).sum().alias('dest_n_deb_in'),
        pl.col('amount').median().alias('dest_amt_med_in'),
        pl.col('amount').quantile(0.90).alias('dest_amt_q90_in'),
    ])

    accts = orig_aggs.rename({'nameOrig': 'acct'}).join(
        dest_aggs.rename({'nameDest': 'acct'}), on='acct', how='full', coalesce=True
    ).with_columns([
        pl.col(c).fill_null(0) for c in [
            'orig_n_orig', 'dest_n_dest', 'orig_u_dest', 'dest_u_orig',
            'orig_n_pay', 'orig_n_tr', 'orig_n_co', 'orig_n_ci', 'orig_n_deb',
            'dest_n_pay_in', 'dest_n_tr_in', 'dest_n_co_in', 'dest_n_ci_in', 'dest_n_deb_in'
        ]
    ]).with_columns([
        (pl.col('orig_n_orig') + pl.col('dest_n_dest')).alias('n_total'),
        pl.min_horizontal('orig_min_s', 'dest_min_s').alias('acct_min_s'),
        pl.max_horizontal('orig_max_s', 'dest_max_s').alias('acct_max_s'),
    ]).with_columns([
        (pl.col('acct_max_s') - pl.col('acct_min_s')).alias('acct_span'),
        (pl.col('orig_n_orig') / pl.col('n_total').clip(lower_bound=1)).alias('orig_role_share'),
    ])

    pair_exact = pl_df.group_by(['nameOrig', 'nameDest', 'type_id']).agg([
        pl.len().alias('pair_exact_cnt'),
        (pl.col('step').max() - pl.col('step').min()).alias('pair_exact_span'),
    ])
    pair_dir = pl_df.group_by(['nameOrig', 'nameDest']).agg([
        pl.len().alias('pair_dir_cnt'),
        (pl.col('step').max() - pl.col('step').min()).alias('pair_dir_span'),
        pl.col('day').n_unique().alias('pair_dir_days'),
        pl.col('amount').median().alias('pair_dir_amt_med'),
    ])
    pair_undir = pl_df.group_by(['u_min', 'u_max']).agg([
        pl.len().alias('pair_undir_cnt'),
        (pl.col('step').max() - pl.col('step').min()).alias('pair_undir_span'),
        pl.col('day').n_unique().alias('pair_undir_days'),
    ])

    pl_df = (
        pl_df
        .join(pair_exact, on=['nameOrig', 'nameDest', 'type_id'], how='left')
        .join(pair_dir, on=['nameOrig', 'nameDest'], how='left')
        .join(pair_undir, on=['u_min', 'u_max'], how='left')
    )

    # =========================================================================
    # 2. CLEAN UNCONTAMINATED BASELINES: OVERALL, PER-MODALITY, AND LOO TOP-3 MAX!
    # =========================================================================
    pl_df = pl_df.with_columns([
        ((pl.col('type_id') >= 3) | (pl.col('pair_undir_span') > 24)).alias('is_clean_alibi'),
        np.sin(2.0 * np.pi * pl.col('hour') / 24.0).alias('sin_h'),
        np.cos(2.0 * np.pi * pl.col('hour') / 24.0).alias('cos_h'),
    ])

    # Leave-One-Out Top-3 amounts per (nameOrig, type_id) and per (nameOrig, modality)!
    orig_type_stats = pl_df.group_by(['nameOrig', 'type_id']).agg([
        pl.len().alias('orig_type_cnt'),
        (pl.col('pair_undir_span') > 24).mean().alias('orig_type_loyalty'),
        (pl.col('pair_undir_cnt') > 1).mean().alias('orig_type_repeat_rate'),
        pl.col('amount').median().alias('orig_type_amt_med'),
        pl.col('amount').quantile(0.75).alias('orig_type_amt_q75'),
        pl.col('amount').quantile(0.90).alias('orig_type_amt_q90'),
        pl.col('amount').top_k(3).alias('ot_top3'),
        pl.col('log_amt').mean().alias('orig_type_log_mean'),
        pl.col('log_amt').std().fill_null(0.0).alias('orig_type_log_std'),
    ]).with_columns([
        pl.col('ot_top3').list.get(0, null_on_oob=True).alias('ot_max1'),
        pl.col('ot_top3').list.get(1, null_on_oob=True).alias('ot_max2'),
        pl.col('ot_top3').list.get(2, null_on_oob=True).alias('ot_max3'),
    ]).drop('ot_top3')

    # Modality-level Clean Alibi Baseline (Agent = CASH_OUT+CASH_IN, Merchant = PAYMENT+DEBIT, P2P = TRANSFER)
    mod_all_stats = pl_df.group_by(['nameOrig', 'modality']).agg([
        pl.len().alias('orig_mod_cnt'),
        pl.col('is_clean_alibi').mean().alias('orig_mod_clean_share'),
        (pl.col('pair_undir_span') > 24).mean().alias('orig_mod_loyalty'),
        pl.col('nameDest').n_unique().alias('orig_mod_u_dest'),
    ])
    mod_clean_stats = pl_df.filter(pl.col('is_clean_alibi')).group_by(['nameOrig', 'modality']).agg([
        pl.len().alias('clean_mod_n'),
        pl.col('amount').median().alias('clean_mod_med'),
        pl.col('amount').quantile(0.90).alias('clean_mod_q90'),
        pl.col('amount').top_k(2).alias('cm_top2'),
        pl.col('log_amt').mean().alias('clean_mod_lmean'),
        pl.col('log_amt').std().fill_null(0.0).alias('clean_mod_lstd'),
    ]).with_columns([
        pl.col('cm_top2').list.get(0, null_on_oob=True).alias('clean_mod_max1'),
        pl.col('cm_top2').list.get(1, null_on_oob=True).alias('clean_mod_max2'),
    ]).drop('cm_top2')

    pl_df = (
        pl_df
        .join(orig_type_stats, on=['nameOrig', 'type_id'], how='left')
        .join(mod_all_stats, on=['nameOrig', 'modality'], how='left')
        .join(mod_clean_stats, on=['nameOrig', 'modality'], how='left')
    )

    clean_orig = pl_df.filter(pl.col('is_clean_alibi')).group_by('nameOrig').agg([
        pl.len().alias('clean_n'),
        pl.col('amount').median().alias('clean_amt_med'),
        pl.col('amount').quantile(0.25).alias('clean_amt_q25'),
        pl.col('amount').quantile(0.75).alias('clean_amt_q75'),
        pl.col('amount').quantile(0.90).alias('clean_amt_q90'),
        pl.col('amount').top_k(2).alias('c_top2'),
        pl.col('log_amt').mean().alias('clean_log_mean'),
        pl.col('log_amt').std().fill_null(0.0).alias('clean_log_std'),
        pl.col('sin_h').mean().alias('clean_sin_h'),
        pl.col('cos_h').mean().alias('clean_cos_h'),
    ]).with_columns([
        pl.col('c_top2').list.get(0, null_on_oob=True).alias('clean_amt_max1'),
        pl.col('c_top2').list.get(1, null_on_oob=True).alias('clean_amt_max2'),
    ]).drop('c_top2')

    pl_df = pl_df.join(clean_orig, on='nameOrig', how='left')

    # Build 24-hour Clean Activity Count Matrix [n_unique_origs x 24] to get:
    #   1) LOO clean count at exact hour and +-1h
    #   2) Exact LOO minimum circular distance (0..12h) to ANY observed clean hour of nameOrig!
    clean_h_counts = (
        pl_df.filter(pl.col('is_clean_alibi'))
        .group_by(['nameOrig', 'hour'])
        .len()
        .to_pandas()
    )
    uniq_origs = np.unique(origs)
    orig_to_idx = pd.Series(np.arange(len(uniq_origs), dtype=np.int32), index=uniq_origs)
    h_mat = np.zeros((len(uniq_origs), 24), dtype=np.int32)
    h_mat[orig_to_idx.loc[clean_h_counts['nameOrig'].values].values, clean_h_counts['hour'].values] = clean_h_counts['len'].values

    row_oidx = orig_to_idx.loc[origs].values
    is_clean_np = pl_df.sort('row_id')['is_clean_alibi'].to_numpy().astype(np.int32)

    # LOO count at exact hour, hour-1, hour+1
    c_h0_loo = h_mat[row_oidx, hours] - is_clean_np
    c_hm1_loo = h_mat[row_oidx, (hours - 1) % 24]
    c_hp1_loo = h_mat[row_oidx, (hours + 1) % 24]
    c_h_pm1_loo = (c_h0_loo + c_hm1_loo + c_hp1_loo).astype(np.float32)

    # Exact LOO minimum circular distance (0..12) to any hour h with count > 0!
    # Precompute circular distance matrix [24, 24]
    hh = np.arange(24)
    circ24 = np.minimum(np.abs(hh[:, None] - hh[None, :]), 24 - np.abs(hh[:, None] - hh[None, :])).astype(np.float32)
    # For each row, check active mask of h_mat[row_oidx] after subtracting self at `hours`
    active_mat = (h_mat > 0)  # [U, 24]
    # Precompute min_dist[u, h] when h itself has count >= 2 or count >= 1:
    # Wait: if h_mat[u, h] > (1 if row is clean else 0), dist is 0!
    # Otherwise, min over h' != h where h_mat[u, h'] > 0!
    min_dist_excl_self_h = np.full((len(uniq_origs), 24), 12.0, dtype=np.float32)
    for h_q in range(24):
        # distance to any h' != h_q with h_mat[:, h'] > 0
        dists = np.where(active_mat, circ24[h_q][None, :], 99.0)
        dists[:, h_q] = 99.0
        md = dists.min(axis=1)
        min_dist_excl_self_h[:, h_q] = np.where(md <= 12.0, md, 12.0)

    has_self_h_loo = c_h0_loo > 0
    orig_min_dist_clean_h = np.where(has_self_h_loo, 0.0, min_dist_excl_self_h[row_oidx, hours]).astype(np.float32)
    orig_clean_active_hours_cnt = active_mat.sum(axis=1)[row_oidx].astype(np.float32)

    all_h_orig = pl_df.group_by('nameOrig').agg([
        pl.col('sin_h').mean().alias('all_sin_h'),
        pl.col('cos_h').mean().alias('all_cos_h'),
    ])
    pl_df = pl_df.join(all_h_orig, on='nameOrig', how='left')

    orig_acct_cols = accts.select([
        pl.col('acct').alias('nameOrig'),
        pl.col('n_total').alias('orig_n_total'),
        pl.col('dest_n_dest').alias('orig_n_as_dest'),
        pl.col('orig_n_orig'),
        pl.col('orig_u_dest'),
        pl.col('acct_span').alias('orig_span'),
        pl.col('orig_role_share'),
        pl.col('orig_n_pay'),
        pl.col('orig_n_tr'),
        pl.col('orig_n_co'),
        pl.col('orig_n_ci'),
        pl.col('orig_n_deb'),
        pl.col('dest_n_tr_in').alias('orig_n_tr_in'),
        pl.col('orig_amt_med_all'),
        pl.col('orig_amt_q25_all'),
        pl.col('orig_amt_q75_all'),
        pl.col('orig_amt_q90_all'),
        pl.col('orig_amt_max_all'),
        pl.col('orig_log_mean_all'),
        pl.col('orig_log_std_all'),
    ])
    dest_acct_cols = accts.select([
        pl.col('acct').alias('nameDest'),
        pl.col('n_total').alias('dest_n_total'),
        pl.col('orig_n_orig').alias('dest_n_as_orig'),
        pl.col('dest_n_dest'),
        pl.col('dest_u_orig'),
        pl.col('acct_span').alias('dest_span'),
        pl.col('orig_role_share').alias('dest_orig_role_share'),
        pl.col('orig_n_tr').alias('dest_n_tr_out'),
        pl.col('orig_n_co').alias('dest_n_co_out'),
        pl.col('dest_n_tr_in'),
        pl.col('dest_n_co_in'),
        pl.col('dest_n_ci_in'),
        pl.col('dest_n_pay_in'),
        pl.col('dest_amt_med_in'),
        pl.col('dest_amt_q90_in'),
    ])
    pl_df = (
        pl_df
        .join(orig_acct_cols, on='nameOrig', how='left')
        .join(dest_acct_cols, on='nameDest', how='left')
        .sort('row_id')
    )
    p_df = pl_df.to_pandas()

    if verbose:
        print(f"  [v2] Baselines & Clean Modality LOO built in {time.time() - t0:.1f}s", flush=True)

    # =========================================================================
    # 3. COMPUTE NODE/ROW-LEVEL PERSONAL ANOMALIES FIRST (SO WE CAN PROPAGATE THEM!)
    # =========================================================================
    eps = 1e-5
    clean_n = p_df['clean_n'].fillna(0).values.astype(np.float32)
    clean_med = p_df['clean_amt_med'].fillna(p_df['orig_amt_med_all']).values.astype(np.float32)
    clean_q75 = p_df['clean_amt_q75'].fillna(p_df['orig_amt_q75_all']).values.astype(np.float32)
    clean_q90 = p_df['clean_amt_q90'].fillna(p_df['orig_amt_q90_all']).values.astype(np.float32)
    clean_lmean = p_df['clean_log_mean'].fillna(p_df['orig_log_mean_all']).values.astype(np.float32)
    clean_lstd = p_df['clean_log_std'].fillna(p_df['orig_log_std_all']).values.astype(np.float32)

    # LOO clean max
    c_max1_s = p_df['clean_amt_max1'].fillna(p_df['orig_amt_max_all'])
    c_max1 = c_max1_s.values.astype(np.float64)
    c_max2 = p_df['clean_amt_max2'].fillna(c_max1_s).values.astype(np.float64)
    clean_max_loo = np.where((is_clean_np == 1) & (np.abs(amts - c_max1) < 1e-6), c_max2, c_max1).astype(np.float32)

    # LOO per-(nameOrig, type_id) top-3 max!
    ot_m1_s = p_df['ot_max1'].fillna(p_df['amount'])
    ot_m2_s = p_df['ot_max2'].fillna(ot_m1_s)
    ot_m3_s = p_df['ot_max3'].fillna(ot_m2_s)
    ot_m1 = ot_m1_s.values.astype(np.float64)
    ot_m2 = ot_m2_s.values.astype(np.float64)
    ot_m3 = ot_m3_s.values.astype(np.float64)
    ot_loo_max = np.where(np.abs(amts - ot_m1) < 1e-6, ot_m2, ot_m1).astype(np.float32)
    ot_loo2_max = np.where(np.abs(amts - ot_m1) < 1e-6, ot_m3,
                  np.where(np.abs(amts - ot_m2) < 1e-6, ot_m3, ot_m2)).astype(np.float32)

    # LOO Clean Modality Baseline (Agent / Merchant / P2P)
    cm_med = np.where(p_df['clean_mod_med'].isna().values, clean_med, p_df['clean_mod_med'].values).astype(np.float32)
    cm_q90 = np.where(p_df['clean_mod_q90'].isna().values, clean_q90, p_df['clean_mod_q90'].values).astype(np.float32)
    cm_lmean = np.where(p_df['clean_mod_lmean'].isna().values, clean_lmean, p_df['clean_mod_lmean'].values).astype(np.float32)
    cm_lstd = np.where(p_df['clean_mod_lstd'].isna().values, clean_lstd, p_df['clean_mod_lstd'].values).astype(np.float32)
    cm_m1 = np.where(p_df['clean_mod_max1'].isna().values, clean_max_loo, p_df['clean_mod_max1'].values).astype(np.float64)
    cm_m2 = np.where(p_df['clean_mod_max2'].isna().values, cm_m1, p_df['clean_mod_max2'].values).astype(np.float64)
    cm_loo_max = np.where((is_clean_np == 1) & (np.abs(amts - cm_m1) < 1e-6), cm_m2, cm_m1).astype(np.float32)

    # FIXED Circular Hour Distance in [0, 12] (zero wrapping bug!)
    csin = p_df['clean_sin_h'].fillna(p_df['all_sin_h']).values.astype(np.float64)
    ccos = p_df['clean_cos_h'].fillna(p_df['all_cos_h']).values.astype(np.float64)
    clean_R = np.sqrt(csin ** 2 + ccos ** 2).astype(np.float32)
    clean_angle = np.arctan2(csin, ccos)
    tx_angle = 2.0 * np.pi * hours.astype(np.float64) / 24.0
    wrapped_diff = np.abs((tx_angle - clean_angle + np.pi) % (2.0 * np.pi) - np.pi)
    circ_dist = (wrapped_diff * 12.0 / np.pi).astype(np.float32)

    clean_n_loo = np.maximum(clean_n - is_clean_np, 0.0)
    clean_h0_frac = (np.maximum(c_h0_loo, 0) / (clean_n_loo + 1.0)).astype(np.float32)
    clean_h_pm1_frac = (np.maximum(c_h_pm1_loo, 0) / (clean_n_loo + 1.0)).astype(np.float32)

    amt_to_clean_med = (amts / (clean_med + eps)).astype(np.float32)
    amt_to_cm_med = (amts / (cm_med + eps)).astype(np.float32)
    amt_to_cm_max = (amts / (cm_loo_max + eps)).astype(np.float32)
    amt_to_ot_loo_max = (amts / (ot_loo_max + eps)).astype(np.float32)
    amt_to_ot_loo2_max = (amts / (ot_loo2_max + eps)).astype(np.float32)

    pspan = p_df['pair_undir_span'].values
    is_new_pair = (pspan <= 24).astype(np.float64)
    mod_loyalty = p_df['orig_mod_loyalty'].fillna(0.0).values.astype(np.float32)
    mod_loyalty_broken = (is_new_pair * mod_loyalty).astype(np.float32)

    # =========================================================================
    # 4. PASS-THROUGH MATCHING + SLIDING WINDOWS + BILATERAL EDGE PROPAGATION
    # =========================================================================
    t1 = time.time()
    work_pd = pd.DataFrame({
        'row_id': np.arange(n, dtype=np.int32),
        'step': steps,
        'type_id': type_ids,
        'amount': amts,
        'nameOrig': origs,
        'nameDest': dests,
        'pair_undir_span': pspan,
        'orig_n_total': p_df['orig_n_total'].values,
        'dest_n_total': p_df['dest_n_total'].values,
    })

    tr_in = work_pd[work_pd['type_id'] == 1][
        ['row_id', 'step', 'amount', 'nameOrig', 'nameDest', 'pair_undir_span']
    ].rename(columns={
        'row_id': 'in_rid', 'step': 'in_step', 'amount': 'in_amt',
        'nameOrig': 'sender', 'nameDest': 'acct', 'pair_undir_span': 'in_pspan'
    })
    tc_out = work_pd[work_pd['type_id'].isin([1, 2])][
        ['row_id', 'step', 'type_id', 'amount', 'nameOrig', 'nameDest', 'pair_undir_span']
    ].rename(columns={
        'row_id': 'out_rid', 'step': 'out_step', 'type_id': 'out_type', 'amount': 'out_amt',
        'nameOrig': 'acct', 'nameDest': 'receiver', 'pair_undir_span': 'out_pspan'
    })

    cand = tr_in.merge(tc_out, on='acct', how='inner')
    cand['dt'] = cand['out_step'] - cand['in_step']
    cand = cand[(cand['dt'] >= 0) & (cand['dt'] <= 48)].copy()
    cand['ratio'] = cand['out_amt'] / cand['in_amt']
    cand = cand[(cand['ratio'] >= 0.75) & (cand['ratio'] <= 1.03)].copy()
    cand['in_new'] = (cand['in_pspan'] <= 24).astype(np.int8)
    cand['out_new'] = (cand['out_pspan'] <= 24).astype(np.int8)
    cand['both_new'] = (cand['in_new'] & cand['out_new']).astype(np.int8)
    cand['ratio_err'] = np.abs(cand['ratio'] - 0.955) + 0.002 * cand['dt'] - 0.5 * cand['both_new'] - 0.2 * (cand['in_new'] | cand['out_new'])

    cand_sorted = cand.sort_values('ratio_err')
    best_fwd = cand_sorted.drop_duplicates('in_rid')
    best_bwd = cand_sorted.drop_duplicates('out_rid')
    fwd_cnt = cand.groupby('in_rid').size()
    fwd_new_cnt = cand[cand['both_new'] == 1].groupby('in_rid').size()
    bwd_cnt = cand.groupby('out_rid').size()
    bwd_new_cnt = cand[cand['both_new'] == 1].groupby('out_rid').size()

    pt_fwd_ratio = np.full(n, -1.0, dtype=np.float32)
    pt_fwd_dt = np.full(n, -1.0, dtype=np.float32)
    pt_fwd_both_new = np.zeros(n, dtype=np.int8)
    pt_fwd_out_new = np.zeros(n, dtype=np.int8)
    pt_fwd_out_type = np.full(n, -1, dtype=np.int8)
    pt_fwd_cnt = np.zeros(n, dtype=np.int16)
    pt_fwd_new_cnt = np.zeros(n, dtype=np.int16)
    best_fwd_target = np.full(n, -1, dtype=np.int32)

    in_rids = best_fwd['in_rid'].values
    pt_fwd_ratio[in_rids] = best_fwd['ratio'].values.astype(np.float32)
    pt_fwd_dt[in_rids] = best_fwd['dt'].values.astype(np.float32)
    pt_fwd_both_new[in_rids] = best_fwd['both_new'].values
    pt_fwd_out_new[in_rids] = best_fwd['out_new'].values
    pt_fwd_out_type[in_rids] = best_fwd['out_type'].values
    best_fwd_target[in_rids] = best_fwd['out_rid'].values.astype(np.int32)
    pt_fwd_cnt[fwd_cnt.index.values] = fwd_cnt.values.astype(np.int16)
    pt_fwd_new_cnt[fwd_new_cnt.index.values] = fwd_new_cnt.values.astype(np.int16)

    pt_bwd_ratio = np.full(n, -1.0, dtype=np.float32)
    pt_bwd_dt = np.full(n, -1.0, dtype=np.float32)
    pt_bwd_both_new = np.zeros(n, dtype=np.int8)
    pt_bwd_in_new = np.zeros(n, dtype=np.int8)
    pt_bwd_cnt = np.zeros(n, dtype=np.int16)
    pt_bwd_new_cnt = np.zeros(n, dtype=np.int16)
    best_bwd_source = np.full(n, -1, dtype=np.int32)

    out_rids = best_bwd['out_rid'].values
    pt_bwd_ratio[out_rids] = best_bwd['ratio'].values.astype(np.float32)
    pt_bwd_dt[out_rids] = best_bwd['dt'].values.astype(np.float32)
    pt_bwd_both_new[out_rids] = best_bwd['both_new'].values
    pt_bwd_in_new[out_rids] = best_bwd['in_new'].values
    best_bwd_source[out_rids] = best_bwd['in_rid'].values.astype(np.int32)
    pt_bwd_cnt[bwd_cnt.index.values] = bwd_cnt.values.astype(np.int16)
    pt_bwd_new_cnt[bwd_new_cnt.index.values] = bwd_new_cnt.values.astype(np.int16)

    # Strict 1-to-1 Greedy Bipartite Matching
    strict_cand = cand[(cand['ratio'] >= 0.85) & (cand['ratio'] <= 1.005)].sort_values('ratio_err')
    used_in = set()
    used_out = set()
    matched_in_rids, matched_out_rids, matched_ratios, matched_dts, matched_accts, matched_bn = [], [], [], [], [], []
    for ir, orid, rat, dt_v, ac, bn in zip(
        strict_cand['in_rid'].values, strict_cand['out_rid'].values,
        strict_cand['ratio'].values, strict_cand['dt'].values,
        strict_cand['acct'].values, strict_cand['both_new'].values
    ):
        if ir not in used_in and orid not in used_out:
            used_in.add(ir)
            used_out.add(orid)
            matched_in_rids.append(ir)
            matched_out_rids.append(orid)
            matched_ratios.append(rat)
            matched_dts.append(dt_v)
            matched_accts.append(ac)
            matched_bn.append(bn)

    matched_in_rids = np.array(matched_in_rids, dtype=np.int32)
    matched_out_rids = np.array(matched_out_rids, dtype=np.int32)
    matched_ratios = np.array(matched_ratios, dtype=np.float32)
    matched_dts = np.array(matched_dts, dtype=np.float32)
    matched_accts = np.array(matched_accts, dtype=np.int64)
    matched_bn = np.array(matched_bn, dtype=np.int8)

    m1_fwd_ratio = np.full(n, -1.0, dtype=np.float32)
    m1_fwd_dt = np.full(n, -1.0, dtype=np.float32)
    m1_fwd_bn = np.zeros(n, dtype=np.int8)
    m1_bwd_ratio = np.full(n, -1.0, dtype=np.float32)
    m1_bwd_dt = np.full(n, -1.0, dtype=np.float32)
    m1_bwd_bn = np.zeros(n, dtype=np.int8)

    m1_fwd_ratio[matched_in_rids] = matched_ratios
    m1_fwd_dt[matched_in_rids] = matched_dts
    m1_fwd_bn[matched_in_rids] = matched_bn
    m1_bwd_ratio[matched_out_rids] = matched_ratios
    m1_bwd_dt[matched_out_rids] = matched_dts
    m1_bwd_bn[matched_out_rids] = matched_bn

    next_tx = np.full(n, -1, dtype=np.int32)
    prev_tx = np.full(n, -1, dtype=np.int32)
    next_tx[matched_in_rids] = matched_out_rids
    prev_tx[matched_out_rids] = matched_in_rids
    # Fallback to best unrestricted match if 1-to-1 didn't link it
    link_fwd = np.where(next_tx >= 0, next_tx, best_fwd_target)
    link_bwd = np.where(prev_tx >= 0, prev_tx, best_bwd_source)

    new_mule_accts = matched_accts[matched_bn == 1]
    mule_vc = pd.Series(new_mule_accts).value_counts()
    all_mule_vc = pd.Series(matched_accts).value_counts()

    orig_mule_pt_cnt = pd.Series(origs).map(mule_vc).fillna(0).values.astype(np.float32)
    dest_mule_pt_cnt = pd.Series(dests).map(mule_vc).fillna(0).values.astype(np.float32)
    orig_all_pt_cnt = pd.Series(origs).map(all_mule_vc).fillna(0).values.astype(np.float32)
    dest_all_pt_cnt = pd.Series(dests).map(all_mule_vc).fillna(0).values.astype(np.float32)

    # =========================================================================
    # 5. SLIDING WINDOWS ON nameOrig AND nameDest
    # =========================================================================
    t2 = time.time()
    is_pay = (type_ids == 0).astype(np.float64)
    is_tr = (type_ids == 1).astype(np.float64)
    is_co = (type_ids == 2).astype(np.float64)
    is_ci = (type_ids == 3).astype(np.float64)
    is_tc = ((type_ids == 1) | (type_ids == 2)).astype(np.float64)
    is_out_cand = (type_ids <= 2).astype(np.float64)
    is_micro12 = ((type_ids == 0) & (amts < 12.0)).astype(np.float64)
    is_micro15 = ((type_ids == 0) & (amts < 15.0)).astype(np.float64)
    is_new_pay = is_pay * is_new_pair
    is_new_tr = is_tr * is_new_pair
    is_new_co = is_co * is_new_pair
    is_new_tc = is_tc * is_new_pair
    is_new_cand = is_out_cand * is_new_pair

    dest_tot_arr = p_df['dest_n_total'].values.astype(np.float32)
    orig_tot_arr = p_df['orig_n_total'].values.astype(np.float32)
    is_mule_hit_tr = (
        (type_ids == 1) & (is_new_pair > 0.5) &
        ((dest_tot_arr <= 6) | (m1_fwd_bn == 1) | (dest_mule_pt_cnt >= 2))
    ).astype(np.float64)

    order_orig = np.lexsort((steps, origs))
    inv_orig = np.empty(n, dtype=np.int32)
    inv_orig[order_orig] = np.arange(n, dtype=np.int32)
    o_accts = origs[order_orig]
    o_steps = steps[order_orig]
    o_keys = o_accts * 10000 + o_steps

    dt_prev_orig = np.full(n, 999.0, dtype=np.float32)
    same_prev = o_accts[1:] == o_accts[:-1]
    dt_prev_orig[1:][same_prev] = (o_steps[1:][same_prev] - o_steps[:-1][same_prev]).astype(np.float32)
    dt_next_orig = np.full(n, 999.0, dtype=np.float32)
    dt_next_orig[:-1][same_prev] = (o_steps[1:][same_prev] - o_steps[:-1][same_prev]).astype(np.float32)
    dt_prev_orig = dt_prev_orig[inv_orig]
    dt_next_orig = dt_next_orig[inv_orig]

    ones_s = np.ones(n, dtype=np.float64)
    amts_s = amts[order_orig]
    pay_s = is_pay[order_orig]
    tr_s = is_tr[order_orig]
    co_s = is_co[order_orig]
    ci_s = is_ci[order_orig]
    tc_s = is_tc[order_orig]
    cand_s = is_out_cand[order_orig]
    np_s = is_new_pair[order_orig]
    npay_s = is_new_pay[order_orig]
    ntr_s = is_new_tr[order_orig]
    nco_s = is_new_co[order_orig]
    ntc_s = is_new_tc[order_orig]
    ncand_s = is_new_cand[order_orig]
    m12_s = is_micro12[order_orig]
    m15_s = is_micro15[order_orig]
    mhit_s = is_mule_hit_tr[order_orig]

    ntc_amt_s = ntc_s * amts_s
    ntr_amt_s = ntr_s * amts_s
    ntr_amt2_s = ntr_s * (amts_s ** 2)
    ncand_amt_s = ncand_s * amts_s
    cand_amt_s = cand_s * amts_s
    amt_cm_med_s = amt_to_cm_med[order_orig].astype(np.float64)

    w0_all, w0_pay, w0_tr, w0_co, w0_np, w0_m12 = _window_sums_by_key(
        o_keys, o_accts, o_steps, [ones_s, pay_s, tr_s, co_s, np_s, m12_s], 0, 0
    )
    w1_tr, w1_pay, w1_npay, w1_m12, w1_nco = _window_sums_by_key(
        o_keys, o_accts, o_steps, [tr_s, pay_s, npay_s, m12_s, nco_s], 1, 1
    )
    b2_m12, b2_npay = _window_sums_by_key(o_keys, o_accts, o_steps, [m12_s, npay_s], 2, 0)
    f2_m12, f2_npay = _window_sums_by_key(o_keys, o_accts, o_steps, [m12_s, npay_s], 0, 2)

    w3_all, w3_pay, w3_npay, w3_m12, w3_m15, w3_tr, w3_ntr, w3_co, w3_nco, w3_mhit, w3_ncand_amt, w3_cand_amt = _window_sums_by_key(
        o_keys, o_accts, o_steps,
        [ones_s, pay_s, npay_s, m12_s, m15_s, tr_s, ntr_s, co_s, nco_s, mhit_s, ncand_amt_s, cand_amt_s], 3, 3
    )
    w6_all, w6_pay, w6_npay, w6_m12, w6_m15, w6_tr, w6_ntr, w6_co, w6_nco, w6_ntc_amt, w6_mhit, w6_ncand_amt, w6_cand_amt = _window_sums_by_key(
        o_keys, o_accts, o_steps,
        [ones_s, pay_s, npay_s, m12_s, m15_s, tr_s, ntr_s, co_s, nco_s, ntc_amt_s, mhit_s, ncand_amt_s, cand_amt_s], 6, 6
    )
    w12_all, w12_tr, w12_ntr, w12_ntr_amt, w12_ntr_amt2, w12_ntc_amt, w12_mhit = _window_sums_by_key(
        o_keys, o_accts, o_steps,
        [ones_s, tr_s, ntr_s, ntr_amt_s, ntr_amt2_s, ntc_amt_s, mhit_s], 12, 12
    )
    w24_tr, w24_ntr, w24_ntr_amt, w24_ntr_amt2, w24_ntc_amt, w24_mhit = _window_sums_by_key(
        o_keys, o_accts, o_steps,
        [tr_s, ntr_s, ntr_amt_s, ntr_amt2_s, ntc_amt_s, mhit_s], 24, 24
    )
    b6_all, b6_amt, b6_ci_amt = _window_sums_by_key(o_keys, o_accts, o_steps, [ones_s, amts_s, ci_s * amts_s], 6, 0)
    b24_all, b24_amt, b24_ci_amt = _window_sums_by_key(o_keys, o_accts, o_steps, [ones_s, amts_s, ci_s * amts_s], 24, 0)
    b72_all, b72_amt = _window_sums_by_key(o_keys, o_accts, o_steps, [ones_s, amts_s], 72, 0)
    f6_all, f6_amt = _window_sums_by_key(o_keys, o_accts, o_steps, [ones_s, amts_s], 0, 6)
    f24_all, f24_amt = _window_sums_by_key(o_keys, o_accts, o_steps, [ones_s, amts_s], 0, 24)

    # Max amount-to-clean-mod-med within +-3h on same nameOrig (catches ATO companion txns like 78307107!)
    w3_max_amt_cm_med_o = _window_max_1d(o_keys, o_accts, o_steps, amt_cm_med_s * cand_s, 3, 3)[inv_orig]
    w6_max_amt_cm_med_o = _window_max_1d(o_keys, o_accts, o_steps, amt_cm_med_s * cand_s, 6, 6)[inv_orig]

    # PAYMENT min/max in +-4 steps
    pay_only_pl = pl.DataFrame({'nameOrig': origs[type_ids == 0], 'step': steps[type_ids == 0], 'amount': amts[type_ids == 0]})
    pay_step_mm = pay_only_pl.group_by(['nameOrig', 'step']).agg([
        pl.col('amount').min().alias('s_min'),
        pl.col('amount').max().alias('s_max'),
    ])
    pay_grid = pay_step_mm.join(pay_step_mm, on='nameOrig', suffix='_2').filter(
        (pl.col('step_2') - pl.col('step')).abs() <= 4
    ).group_by(['nameOrig', 'step']).agg([
        pl.col('s_min_2').min().alias('pay_w4_min_amt'),
        pl.col('s_max_2').max().alias('pay_w4_max_amt'),
    ])
    pl_pay_mm = pl.DataFrame({'nameOrig': origs, 'step': steps, 'row_id': np.arange(n, dtype=np.int32)}).join(
        pay_grid, on=['nameOrig', 'step'], how='left'
    ).sort('row_id')
    pay_w4_min = pl_pay_mm['pay_w4_min_amt'].fill_null(-1.0).to_numpy().astype(np.float32)
    pay_w4_max = pl_pay_mm['pay_w4_max_amt'].fill_null(-1.0).to_numpy().astype(np.float32)

    # TRANSFER max single-step count in +-12 steps (Payroll vs Structuring)
    tr_only_pl = pl.DataFrame({'nameOrig': origs[type_ids == 1], 'step': steps[type_ids == 1]})
    tr_step_agg = tr_only_pl.group_by(['nameOrig', 'step']).agg([pl.len().alias('s_tr_cnt')])
    tr_grid = tr_step_agg.join(tr_step_agg, on='nameOrig', suffix='_2').filter(
        (pl.col('step_2') - pl.col('step')).abs() <= 12
    ).group_by(['nameOrig', 'step']).agg([
        pl.col('s_tr_cnt_2').max().alias('tr_w12_max_step_cnt'),
        pl.len().alias('tr_w12_active_steps'),
    ])
    pl_tr_pk = pl.DataFrame({'nameOrig': origs, 'step': steps, 'row_id': np.arange(n, dtype=np.int32)}).join(
        tr_grid, on=['nameOrig', 'step'], how='left'
    ).sort('row_id')
    tr_w12_max_step_cnt = pl_tr_pk['tr_w12_max_step_cnt'].fill_null(0).to_numpy().astype(np.float32)
    tr_w12_active_steps = pl_tr_pk['tr_w12_active_steps'].fill_null(0).to_numpy().astype(np.float32)

    # Incoming sliding windows on nameDest
    order_dest = np.lexsort((steps, dests))
    inv_dest = np.empty(n, dtype=np.int32)
    inv_dest[order_dest] = np.arange(n, dtype=np.int32)
    d_accts = dests[order_dest]
    d_steps = steps[order_dest]
    d_keys = d_accts * 10000 + d_steps

    dt_prev_dest = np.full(n, 999.0, dtype=np.float32)
    same_prev_d = d_accts[1:] == d_accts[:-1]
    dt_prev_dest[1:][same_prev_d] = (d_steps[1:][same_prev_d] - d_steps[:-1][same_prev_d]).astype(np.float32)
    dt_next_dest = np.full(n, 999.0, dtype=np.float32)
    dt_next_dest[:-1][same_prev_d] = (d_steps[1:][same_prev_d] - d_steps[:-1][same_prev_d]).astype(np.float32)
    dt_prev_dest = dt_prev_dest[inv_dest]
    dt_next_dest = dt_next_dest[inv_dest]

    d_ntr_s = is_new_tr[order_dest]
    d_ntr_amt_s = d_ntr_s * amts[order_dest]
    dw0_all = _window_sums_by_key(d_keys, d_accts, d_steps, [ones_s], 0, 0)[0]
    dw6_all = _window_sums_by_key(d_keys, d_accts, d_steps, [ones_s], 6, 6)[0]
    dw24_all = _window_sums_by_key(d_keys, d_accts, d_steps, [ones_s], 24, 24)[0]
    dw12_ntr, dw12_ntr_amt = _window_sums_by_key(d_keys, d_accts, d_steps, [d_ntr_s, d_ntr_amt_s], 12, 12)

    # Cross-role split/aggregate flow conservation
    cs_d_ntr_amt = np.concatenate(([0.0], np.cumsum(d_ntr_amt_s)))
    cs_d_ntr_cnt = np.concatenate(([0.0], np.cumsum(d_ntr_s)))
    L_in24 = np.searchsorted(d_keys, origs * 10000 + (steps - 24), side='left')
    R_in24 = np.searchsorted(d_keys, origs * 10000 + steps, side='right')
    L_in12 = np.searchsorted(d_keys, origs * 10000 + (steps - 12), side='left')
    R_in12 = np.searchsorted(d_keys, origs * 10000 + (steps + 12), side='right')
    orig_in_ntr_amt_b24 = (cs_d_ntr_amt[R_in24] - cs_d_ntr_amt[L_in24]).astype(np.float32)
    orig_in_ntr_amt_w12 = (cs_d_ntr_amt[R_in12] - cs_d_ntr_amt[L_in12]).astype(np.float32)
    orig_in_ntr_cnt_w12 = (cs_d_ntr_cnt[R_in12] - cs_d_ntr_cnt[L_in12]).astype(np.float32)

    cs_o_ntc_amt = np.concatenate(([0.0], np.cumsum(ntc_amt_s)))
    cs_o_ntc_cnt = np.concatenate(([0.0], np.cumsum(ntc_s)))
    L_out24 = np.searchsorted(o_keys, dests * 10000 + steps, side='left')
    R_out24 = np.searchsorted(o_keys, dests * 10000 + (steps + 24), side='right')
    L_out12 = np.searchsorted(o_keys, dests * 10000 + (steps - 12), side='left')
    R_out12 = np.searchsorted(o_keys, dests * 10000 + (steps + 12), side='right')
    dest_out_ntc_amt_f24 = (cs_o_ntc_amt[R_out24] - cs_o_ntc_amt[L_out24]).astype(np.float32)
    dest_out_ntc_amt_w12 = (cs_o_ntc_amt[R_out12] - cs_o_ntc_amt[L_out12]).astype(np.float32)
    dest_out_ntc_cnt_w12 = (cs_o_ntc_cnt[R_out12] - cs_o_ntc_cnt[L_out12]).astype(np.float32)
    dest_in_ntr_amt_w12 = dw12_ntr_amt[inv_dest]

    # Pair inter-arrival
    u_min_arr = p_df['u_min'].values
    u_max_arr = p_df['u_max'].values
    order_pair = np.lexsort((steps, u_max_arr, u_min_arr))
    inv_pair = np.empty(n, dtype=np.int32)
    inv_pair[order_pair] = np.arange(n, dtype=np.int32)
    p_u1, p_u2, p_st = u_min_arr[order_pair], u_max_arr[order_pair], steps[order_pair]
    same_p = (p_u1[1:] == p_u1[:-1]) & (p_u2[1:] == p_u2[:-1])
    dt_prev_pair = np.full(n, 9999.0, dtype=np.float32)
    dt_next_pair = np.full(n, 9999.0, dtype=np.float32)
    dt_prev_pair[1:][same_p] = (p_st[1:][same_p] - p_st[:-1][same_p]).astype(np.float32)
    dt_next_pair[:-1][same_p] = (p_st[1:][same_p] - p_st[:-1][same_p]).astype(np.float32)
    dt_prev_pair = dt_prev_pair[inv_pair]
    dt_next_pair = dt_next_pair[inv_pair]

    # Unpack key orig window series back to row order
    w12_ntr_o = w12_ntr[inv_orig]
    w12_mhit_o = w12_mhit[inv_orig]
    w6_m12_o = w6_m12[inv_orig]
    w6_ncand_amt_o = w6_ncand_amt[inv_orig]
    w6_np_drain_ratio = (w6_ncand_amt_o / (clean_med + eps)).astype(np.float32)
    w12_ntc_amt_o = w12_ntc_amt[inv_orig]

    orig_split_flow_ratio_w12 = np.where(
        orig_in_ntr_amt_w12 > 1.0, w12_ntc_amt_o / (orig_in_ntr_amt_w12 + eps), -1.0
    ).astype(np.float32)
    dest_split_flow_ratio_w12 = np.where(
        dest_in_ntr_amt_w12 > 1.0, dest_out_ntc_amt_w12 / (dest_in_ntr_amt_w12 + eps), -1.0
    ).astype(np.float32)

    # =========================================================================
    # 6. BILATERAL UPSTREAM <-> DOWNSTREAM FEATURE PROPAGATION & ANOM-MULE SCORE
    # =========================================================================
    #First compute High-Purity Anomaly Mule Count: matched 1-to-1 new-pair pass-throughs where
    # EITHER upstream sender had an anomaly/burst OR downstream went to ephemeral/chain!
    ir_arr = matched_in_rids
    or_arr = matched_out_rids
    is_anom_pt = (matched_bn == 1) & (
        (amt_to_cm_med[ir_arr] > 2.0) |
        (orig_min_dist_clean_h[ir_arr] >= 1.0) |
        (w12_ntr_o[ir_arr] >= 2) |
        (w6_m12_o[ir_arr] >= 2) |
        (orig_tot_arr[ir_arr] <= 6) |
        (dest_tot_arr[or_arr] <= 6) |
        (next_tx[or_arr] >= 0) |
        (prev_tx[ir_arr] >= 0)
    )
    pure_mule_vc = pd.Series(matched_accts[is_anom_pt]).value_counts()
    orig_pure_mule_cnt = pd.Series(origs).map(pure_mule_vc).fillna(0).values.astype(np.float32)
    dest_pure_mule_cnt = pd.Series(dests).map(pure_mule_vc).fillna(0).values.astype(np.float32)

    # Multi-hop chain propagation with pure_mule_cnt & sender anomaly propagation!
    chain_fwd_hops = np.zeros(n, dtype=np.int8)
    chain_bwd_hops = np.zeros(n, dtype=np.int8)
    chain_end_cashout = np.zeros(n, dtype=np.int8)
    chain_max_mule = np.maximum(orig_mule_pt_cnt, dest_mule_pt_cnt).copy()
    chain_max_pure_mule = np.maximum(orig_pure_mule_cnt, dest_pure_mule_cnt).copy()
    chain_min_acct_tot = np.minimum(orig_tot_arr, dest_tot_arr).copy()
    chain_origin_amt_ratio = amt_to_cm_med.copy()
    chain_origin_w12_ntr = w12_ntr_o.copy()
    chain_origin_min_hdist = orig_min_dist_clean_h.copy()

    cur_f = next_tx.copy()
    for hop in range(1, 6):
        valid = cur_f >= 0
        if not np.any(valid):
            break
        chain_fwd_hops[valid] = hop
        vt = cur_f[valid]
        chain_end_cashout[valid] = (type_ids[vt] == 2).astype(np.int8)
        chain_max_mule[valid] = np.maximum(chain_max_mule[valid], np.maximum(orig_mule_pt_cnt[vt], dest_mule_pt_cnt[vt]))
        chain_max_pure_mule[valid] = np.maximum(chain_max_pure_mule[valid], np.maximum(orig_pure_mule_cnt[vt], dest_pure_mule_cnt[vt]))
        chain_min_acct_tot[valid] = np.minimum(chain_min_acct_tot[valid], chain_min_acct_tot[vt])
        cur_f[valid] = next_tx[vt]

    cur_b = prev_tx.copy()
    for hop in range(1, 6):
        valid = cur_b >= 0
        if not np.any(valid):
            break
        chain_bwd_hops[valid] = hop
        vs = cur_b[valid]
        chain_max_mule[valid] = np.maximum(chain_max_mule[valid], np.maximum(orig_mule_pt_cnt[vs], dest_mule_pt_cnt[vs]))
        chain_max_pure_mule[valid] = np.maximum(chain_max_pure_mule[valid], np.maximum(orig_pure_mule_cnt[vs], dest_pure_mule_cnt[vs]))
        chain_min_acct_tot[valid] = np.minimum(chain_min_acct_tot[valid], chain_min_acct_tot[vs])
        # Propagate the ROOT SENDER's anomalies all the way to the final CASH_OUT!
        chain_origin_amt_ratio[valid] = amt_to_cm_med[vs]
        chain_origin_w12_ntr[valid] = np.maximum(chain_origin_w12_ntr[valid], w12_ntr_o[vs])
        chain_origin_min_hdist[valid] = np.maximum(chain_origin_min_hdist[valid], orig_min_dist_clean_h[vs])
        cur_b[valid] = prev_tx[vs]

    # Direct 1-hop Upstream (`link_bwd`) features pulled onto `out_tx`
    has_up = link_bwd >= 0
    safe_up = np.where(has_up, link_bwd, 0)
    up_amt_cm_med = np.where(has_up, amt_to_cm_med[safe_up], -1.0).astype(np.float32)
    up_amt_loo_max = np.where(has_up, amt_to_ot_loo_max[safe_up], -1.0).astype(np.float32)
    up_circ_dist = np.where(has_up, circ_dist[safe_up], -1.0).astype(np.float32)
    up_min_hdist = np.where(has_up, orig_min_dist_clean_h[safe_up], -1.0).astype(np.float32)
    up_h_pm1_frac = np.where(has_up, clean_h_pm1_frac[safe_up], -1.0).astype(np.float32)
    up_w6_drain = np.where(has_up, w6_np_drain_ratio[safe_up], -1.0).astype(np.float32)
    up_w12_ntr = np.where(has_up, w12_ntr_o[safe_up], -1.0).astype(np.float32)
    up_w12_mhit = np.where(has_up, w12_mhit_o[safe_up], -1.0).astype(np.float32)
    up_w6_m12 = np.where(has_up, w6_m12_o[safe_up], -1.0).astype(np.float32)
    up_orig_tot = np.where(has_up, orig_tot_arr[safe_up], -1.0).astype(np.float32)
    up_pure_mule = np.where(has_up, orig_pure_mule_cnt[safe_up], -1.0).astype(np.float32)
    up_loy_broken = np.where(has_up, mod_loyalty_broken[safe_up], -1.0).astype(np.float32)

    # Direct 1-hop Downstream (`link_fwd`) features pulled onto `in_tx`
    has_dn = link_fwd >= 0
    safe_dn = np.where(has_dn, link_fwd, 0)
    dn_is_new_pair = np.where(has_dn, is_new_pair[safe_dn], -1.0).astype(np.float32)
    dn_loy_broken = np.where(has_dn, mod_loyalty_broken[safe_dn], -1.0).astype(np.float32)
    dn_amt_cm_max = np.where(has_dn, amt_to_cm_max[safe_dn], -1.0).astype(np.float32)
    dn_circ_dist = np.where(has_dn, circ_dist[safe_dn], -1.0).astype(np.float32)
    dn_min_hdist = np.where(has_dn, orig_min_dist_clean_h[safe_dn], -1.0).astype(np.float32)
    dn_dest_tot = np.where(has_dn, dest_tot_arr[safe_dn], -1.0).astype(np.float32)
    dn_dest_pure_mule = np.where(has_dn, dest_pure_mule_cnt[safe_dn], -1.0).astype(np.float32)
    dn_w12_ntr = np.where(has_dn, w12_ntr_o[safe_dn], -1.0).astype(np.float32)
    dn_split_ratio = np.where(has_dn, orig_split_flow_ratio_w12[safe_dn], -1.0).astype(np.float32)

    # Structuring CV
    w12_ntr_amt_o = w12_ntr_amt[inv_orig]
    w12_ntr_amt2_o = w12_ntr_amt2[inv_orig]
    w12_ntr_mean = w12_ntr_amt_o / np.maximum(w12_ntr_o, 1.0)
    w12_ntr_var = np.maximum(w12_ntr_amt2_o / np.maximum(w12_ntr_o, 1.0) - w12_ntr_mean ** 2, 0.0)
    w12_ntr_cv = np.where(w12_ntr_o >= 2, np.sqrt(w12_ntr_var) / (w12_ntr_mean + eps), -1.0).astype(np.float32)

    w24_ntr_o = w24_ntr[inv_orig]
    w24_ntr_amt_o = w24_ntr_amt[inv_orig]
    w24_ntr_amt2_o = w24_ntr_amt2[inv_orig]
    w24_ntr_mean = w24_ntr_amt_o / np.maximum(w24_ntr_o, 1.0)
    w24_ntr_var = np.maximum(w24_ntr_amt2_o / np.maximum(w24_ntr_o, 1.0) - w24_ntr_mean ** 2, 0.0)
    w24_ntr_cv = np.where(w24_ntr_o >= 2, np.sqrt(w24_ntr_var) / (w24_ntr_mean + eps), -1.0).astype(np.float32)

    dest_med_in = p_df['dest_amt_med_in'].fillna(amts.mean()).values.astype(np.float32)

    feats = {
        # --- Pillar 1: Scale, Zones & Cyclical Time ---
        'type_id': type_ids,
        'modality': modality,
        'amount': amts.astype(np.float32),
        'log_amt': log_amts.astype(np.float32),
        'is_micro_12': (amts < 12.0).astype(np.int8),
        'is_micro_15': (amts < 15.0).astype(np.int8),
        'is_deadzone_12_55': ((amts >= 12.0) & (amts <= 55.0)).astype(np.int8),
        'hour': hours,
        'sin_h': p_df['sin_h'].values.astype(np.float32),
        'cos_h': p_df['cos_h'].values.astype(np.float32),
        'is_biz_hour': ((hours >= 9) & (hours <= 14)).astype(np.int8),
        'dist_sim_start': np.minimum(steps - min_step, 72).astype(np.float32),
        'dist_sim_end': np.minimum(max_step - steps, 72).astype(np.float32),

        # --- Pillar 2: Account Topology ---
        'orig_n_total': orig_tot_arr,
        'orig_n_orig': p_df['orig_n_orig'].values.astype(np.float32),
        'orig_n_as_dest': p_df['orig_n_as_dest'].values.astype(np.float32),
        'orig_u_dest': p_df['orig_u_dest'].values.astype(np.float32),
        'orig_span': p_df['orig_span'].values.astype(np.float32),
        'orig_role_share': p_df['orig_role_share'].values.astype(np.float32),
        'orig_dest_div_ratio': (p_df['orig_u_dest'].values / np.maximum(p_df['orig_n_orig'].values, 1)).astype(np.float32),
        'orig_n_pay': p_df['orig_n_pay'].values.astype(np.float32),
        'orig_n_tr': p_df['orig_n_tr'].values.astype(np.float32),
        'orig_n_co': p_df['orig_n_co'].values.astype(np.float32),
        'orig_n_ci': p_df['orig_n_ci'].values.astype(np.float32),
        'orig_n_deb': p_df['orig_n_deb'].values.astype(np.float32),
        'orig_n_tr_in': p_df['orig_n_tr_in'].values.astype(np.float32),
        'orig_is_ephem_le6': (orig_tot_arr <= 6).astype(np.int8),

        'dest_n_total': dest_tot_arr,
        'dest_n_dest': p_df['dest_n_dest'].values.astype(np.float32),
        'dest_n_as_orig': p_df['dest_n_as_orig'].values.astype(np.float32),
        'dest_u_orig': p_df['dest_u_orig'].values.astype(np.float32),
        'dest_span': p_df['dest_span'].values.astype(np.float32),
        'dest_orig_role_share': p_df['dest_orig_role_share'].values.astype(np.float32),
        'dest_orig_div_ratio': (p_df['dest_u_orig'].values / np.maximum(p_df['dest_n_dest'].values, 1)).astype(np.float32),
        'dest_n_tr_out': p_df['dest_n_tr_out'].values.astype(np.float32),
        'dest_n_co_out': p_df['dest_n_co_out'].values.astype(np.float32),
        'dest_n_tr_in': p_df['dest_n_tr_in'].values.astype(np.float32),
        'dest_n_co_in': p_df['dest_n_co_in'].values.astype(np.float32),
        'dest_is_ephem_le6': (dest_tot_arr <= 6).astype(np.int8),
        'dest_is_sink1': ((dest_tot_arr == 1) & (p_df['dest_n_as_orig'].values == 0)).astype(np.int8),

        # --- Pillar 3: Multi-Modal Counterparty Loyalty ---
        'pair_exact_cnt': p_df['pair_exact_cnt'].values.astype(np.float32),
        'pair_exact_span': p_df['pair_exact_span'].values.astype(np.float32),
        'pair_dir_cnt': p_df['pair_dir_cnt'].values.astype(np.float32),
        'pair_dir_span': p_df['pair_dir_span'].values.astype(np.float32),
        'pair_dir_days': p_df['pair_dir_days'].values.astype(np.float32),
        'pair_undir_cnt': p_df['pair_undir_cnt'].values.astype(np.float32),
        'pair_undir_span': p_df['pair_undir_span'].values.astype(np.float32),
        'pair_undir_days': p_df['pair_undir_days'].values.astype(np.float32),
        'is_new_pair_24h': is_new_pair.astype(np.int8),
        'dt_prev_pair': dt_prev_pair,
        'dt_next_pair': dt_next_pair,
        'dt_nearest_pair': np.minimum(dt_prev_pair, dt_next_pair),
        'orig_type_cnt': p_df['orig_type_cnt'].values.astype(np.float32),
        'orig_type_loyalty': p_df['orig_type_loyalty'].values.astype(np.float32),
        'orig_type_repeat_rate': p_df['orig_type_repeat_rate'].values.astype(np.float32),
        'loyalty_broken_anom': (is_new_pair * p_df['orig_type_loyalty'].values).astype(np.float32),
        'orig_mod_cnt': p_df['orig_mod_cnt'].values.astype(np.float32),
        'orig_mod_loyalty': mod_loyalty,
        'orig_mod_clean_share': p_df['orig_mod_clean_share'].values.astype(np.float32),
        'orig_mod_u_dest': p_df['orig_mod_u_dest'].values.astype(np.float32),
        'mod_loyalty_broken': mod_loyalty_broken,

        # --- Pillar 4: LOO Clean Personal & Modality Baselines + Fixed Hour Support ---
        'clean_n': clean_n,
        'clean_amt_med': clean_med,
        'amt_to_clean_med': amt_to_clean_med,
        'amt_to_clean_q75': (amts / (clean_q75 + eps)).astype(np.float32),
        'amt_to_clean_q90': (amts / (clean_q90 + eps)).astype(np.float32),
        'amt_to_clean_max_loo': (amts / (clean_max_loo + eps)).astype(np.float32),
        'log_amt_z_clean': ((log_amts - clean_lmean) / (clean_lstd + 0.1)).astype(np.float32),

        'clean_mod_n': p_df['clean_mod_n'].fillna(0).values.astype(np.float32),
        'clean_mod_med': cm_med,
        'amt_to_clean_mod_med': amt_to_cm_med,
        'amt_to_clean_mod_q90': (amts / (cm_q90 + eps)).astype(np.float32),
        'amt_to_clean_mod_max_loo': amt_to_cm_max,
        'log_amt_z_clean_mod': ((log_amts - cm_lmean) / (cm_lstd + 0.1)).astype(np.float32),

        'amt_to_orig_type_med': (amts / (p_df['orig_type_amt_med'].values + eps)).astype(np.float32),
        'amt_to_ot_loo_max': amt_to_ot_loo_max,
        'amt_to_ot_loo2_max': amt_to_ot_loo2_max,
        'log_amt_z_orig_type': ((log_amts - p_df['orig_type_log_mean'].values) / (p_df['orig_type_log_std'].values + 0.1)).astype(np.float32),
        'amt_to_dest_med': (amts / (dest_med_in + eps)).astype(np.float32),
        'amt_to_pair_med': (amts / (p_df['pair_dir_amt_med'].values + eps)).astype(np.float32),

        'clean_hour_R': clean_R,
        'orig_hour_circ_dist': circ_dist,
        'orig_hour_weighted_dist': (circ_dist * clean_R).astype(np.float32),
        'orig_min_dist_clean_h': orig_min_dist_clean_h,
        'orig_clean_active_hours_cnt': orig_clean_active_hours_cnt,
        'clean_h0_frac': clean_h0_frac,
        'clean_h_pm1_frac': clean_h_pm1_frac,
        'clean_h_pm1_cnt_loo': np.maximum(c_h_pm1_loo, 0.0),

        # --- Pillar 5: Multi-Scale Velocity, Testing Bursts, Structuring & Episode Drain ---
        'dt_prev_orig': dt_prev_orig,
        'dt_next_orig': dt_next_orig,
        'dt_prev_dest': dt_prev_dest,
        'dt_next_dest': dt_next_dest,
        'w0_orig_all': w0_all[inv_orig],
        'w0_orig_pay': w0_pay[inv_orig],
        'w0_orig_tr': w0_tr[inv_orig],
        'w0_orig_co': w0_co[inv_orig],
        'w0_orig_np': w0_np[inv_orig],
        'w0_orig_m12': w0_m12[inv_orig],
        'w1_orig_tr': w1_tr[inv_orig],
        'w1_orig_pay': w1_pay[inv_orig],
        'w1_orig_npay': w1_npay[inv_orig],
        'w1_orig_m12': w1_m12[inv_orig],
        'w1_orig_nco': w1_nco[inv_orig],
        'b2_orig_m12': b2_m12[inv_orig],
        'f2_orig_m12': f2_m12[inv_orig],
        'b2_orig_npay': b2_npay[inv_orig],
        'f2_orig_npay': f2_npay[inv_orig],
        'w3_orig_all': w3_all[inv_orig],
        'w3_orig_pay': w3_pay[inv_orig],
        'w3_orig_npay': w3_npay[inv_orig],
        'w3_orig_m12': w3_m12[inv_orig],
        'w3_orig_m15': w3_m15[inv_orig],
        'w3_orig_tr': w3_tr[inv_orig],
        'w3_orig_ntr': w3_ntr[inv_orig],
        'w3_orig_co': w3_co[inv_orig],
        'w3_orig_nco': w3_nco[inv_orig],
        'w6_orig_all': w6_all[inv_orig],
        'w6_orig_pay': w6_pay[inv_orig],
        'w6_orig_npay': w6_npay[inv_orig],
        'w6_orig_m12': w6_m12_o,
        'w6_orig_m15': w6_m15[inv_orig],
        'w6_orig_tr': w6_tr[inv_orig],
        'w6_orig_ntr': w6_ntr[inv_orig],
        'w6_orig_co': w6_co[inv_orig],
        'w6_orig_nco': w6_nco[inv_orig],
        'w12_orig_all': w12_all[inv_orig],
        'w12_orig_tr': w12_tr[inv_orig],
        'w12_orig_ntr': w12_ntr_o,
        'w24_orig_tr': w24_tr[inv_orig],
        'w24_orig_ntr': w24_ntr_o,

        # Episode-wide drain & companion peak anomaly
        'w3_np_drain_to_clean_med': (w3_ncand_amt[inv_orig] / (clean_med + eps)).astype(np.float32),
        'w3_all_drain_to_clean_med': (w3_cand_amt[inv_orig] / (clean_med + eps)).astype(np.float32),
        'w6_np_drain_to_clean_med': w6_np_drain_ratio,
        'w6_all_drain_to_clean_med': (w6_cand_amt[inv_orig] / (clean_med + eps)).astype(np.float32),
        'w3_max_amt_cm_med': w3_max_amt_cm_med_o,
        'w6_max_amt_cm_med': w6_max_amt_cm_med_o,

        # Testing Burst contrast
        'pay_w4_min_amt': pay_w4_min,
        'pay_w4_max_amt': pay_w4_max,
        'pay_w4_max_min_ratio': np.where(pay_w4_min > 0, pay_w4_max / (pay_w4_min + 0.01), -1.0).astype(np.float32),
        'pay_w4_min_to_clean_med': np.where(pay_w4_min > 0, pay_w4_min / (cm_med + eps), -1.0).astype(np.float32),
        'pay_w6_m12_share': (w6_m12_o / np.maximum(w6_pay[inv_orig], 1.0)).astype(np.float32),

        # Structuring vs Payroll contrast
        'tr_w12_max_step_cnt': tr_w12_max_step_cnt,
        'tr_w12_active_steps': tr_w12_active_steps,
        'tr_cadence_w1_over_w12': (w1_tr[inv_orig] / np.maximum(w12_tr[inv_orig], 1.0)).astype(np.float32),
        'tr_cadence_step_density': (w12_tr[inv_orig] / np.maximum(tr_w12_active_steps, 1.0)).astype(np.float32),
        'w12_ntr_mean_amt': w12_ntr_mean.astype(np.float32),
        'w12_ntr_cv': w12_ntr_cv,
        'w24_ntr_cv': w24_ntr_cv,
        'amt_to_w12_ntr_mean': np.where(w12_ntr_o >= 2, amts / (w12_ntr_mean + eps), -1.0).astype(np.float32),

        # Causal velocity
        'b6_orig_all': b6_all[inv_orig],
        'b24_orig_all': b24_all[inv_orig],
        'b72_orig_all': b72_all[inv_orig],
        'b24_orig_amt': b24_amt[inv_orig],
        'b24_net_out_minus_ci': (b24_amt[inv_orig] - b24_ci_amt[inv_orig]).astype(np.float32),
        'f6_orig_all': f6_all[inv_orig],
        'f24_orig_all': f24_all[inv_orig],
        'dw0_dest_all': dw0_all[inv_dest],
        'dw6_dest_all': dw6_all[inv_dest],
        'dw24_dest_all': dw24_all[inv_dest],
        'dw12_dest_ntr': dw12_ntr[inv_dest],

        # --- Pillar 6 & 7: Pass-Through, Split Flow, High-Purity Mule & Bilateral Propagation ---
        'pt_fwd_ratio': pt_fwd_ratio,
        'pt_fwd_dt': pt_fwd_dt,
        'pt_fwd_both_new': pt_fwd_both_new,
        'pt_fwd_out_new': pt_fwd_out_new,
        'pt_fwd_out_type': pt_fwd_out_type,
        'pt_fwd_cnt': pt_fwd_cnt,
        'pt_fwd_new_cnt': pt_fwd_new_cnt,
        'pt_bwd_ratio': pt_bwd_ratio,
        'pt_bwd_dt': pt_bwd_dt,
        'pt_bwd_both_new': pt_bwd_both_new,
        'pt_bwd_in_new': pt_bwd_in_new,
        'pt_bwd_cnt': pt_bwd_cnt,
        'pt_bwd_new_cnt': pt_bwd_new_cnt,

        'm1_fwd_ratio': m1_fwd_ratio,
        'm1_fwd_dt': m1_fwd_dt,
        'm1_fwd_bn': m1_fwd_bn,
        'm1_bwd_ratio': m1_bwd_ratio,
        'm1_bwd_dt': m1_bwd_dt,
        'm1_bwd_bn': m1_bwd_bn,

        'orig_in_ntr_amt_w12': orig_in_ntr_amt_w12,
        'orig_in_ntr_cnt_w12': orig_in_ntr_cnt_w12,
        'orig_split_flow_ratio_w12': orig_split_flow_ratio_w12,
        'orig_bwd_in_to_amt_ratio': np.where(orig_in_ntr_amt_b24 > 1.0, amts / (orig_in_ntr_amt_b24 + eps), -1.0).astype(np.float32),
        'dest_out_ntc_amt_w12': dest_out_ntc_amt_w12,
        'dest_out_ntc_cnt_w12': dest_out_ntc_cnt_w12,
        'dest_split_flow_ratio_w12': dest_split_flow_ratio_w12,
        'dest_fwd_out_to_amt_ratio': np.where(amts > 1.0, dest_out_ntc_amt_f24 / (amts + eps), -1.0).astype(np.float32),

        'orig_mule_pt_cnt': orig_mule_pt_cnt,
        'dest_mule_pt_cnt': dest_mule_pt_cnt,
        'orig_pure_mule_cnt': orig_pure_mule_cnt,
        'dest_pure_mule_cnt': dest_pure_mule_cnt,
        'orig_pure_mule_rate': (orig_pure_mule_cnt / np.maximum(p_df['orig_n_tr_in'].values, 1)).astype(np.float32),
        'dest_pure_mule_rate': (dest_pure_mule_cnt / np.maximum(p_df['dest_n_tr_in'].values, 1)).astype(np.float32),
        'orig_all_pt_cnt': orig_all_pt_cnt,
        'dest_all_pt_cnt': dest_all_pt_cnt,

        'chain_fwd_hops': chain_fwd_hops,
        'chain_bwd_hops': chain_bwd_hops,
        'chain_total_hops': (chain_fwd_hops + chain_bwd_hops).astype(np.int8),
        'chain_end_cashout': chain_end_cashout,
        'chain_max_mule': chain_max_mule,
        'chain_max_pure_mule': chain_max_pure_mule,
        'chain_min_acct_tot': chain_min_acct_tot,
        'chain_origin_amt_ratio': chain_origin_amt_ratio,
        'chain_origin_w12_ntr': chain_origin_w12_ntr,
        'chain_origin_min_hdist': chain_origin_min_hdist,

        # Bilateral 1-hop Upstream Sender (`up_*`) & Downstream Receiver (`dn_*`) Propagated Features!
        'up_amt_cm_med': up_amt_cm_med,
        'up_amt_loo_max': up_amt_loo_max,
        'up_circ_dist': up_circ_dist,
        'up_min_hdist': up_min_hdist,
        'up_h_pm1_frac': up_h_pm1_frac,
        'up_w6_drain': up_w6_drain,
        'up_w12_ntr': up_w12_ntr,
        'up_w12_mhit': up_w12_mhit,
        'up_w6_m12': up_w6_m12,
        'up_orig_tot': up_orig_tot,
        'up_pure_mule': up_pure_mule,
        'up_loy_broken': up_loy_broken,

        'dn_is_new_pair': dn_is_new_pair,
        'dn_loy_broken': dn_loy_broken,
        'dn_amt_cm_max': dn_amt_cm_max,
        'dn_circ_dist': dn_circ_dist,
        'dn_min_hdist': dn_min_hdist,
        'dn_dest_tot': dn_dest_tot,
        'dn_dest_pure_mule': dn_dest_pure_mule,
        'dn_w12_ntr': dn_w12_ntr,
        'dn_split_ratio': dn_split_ratio,

        # Episode Mule Spillover
        'w3_orig_mule_hits': w3_mhit[inv_orig],
        'w6_orig_mule_hits': w6_mhit[inv_orig],
        'w12_orig_mule_hits': w12_mhit_o,
        'w24_orig_mule_hits': w24_mhit[inv_orig],
        'w12_orig_mule_hit_share': (w12_mhit_o / np.maximum(w12_ntr_o, 1.0)).astype(np.float32),
        'w24_orig_mule_hit_share': (w24_mhit[inv_orig] / np.maximum(w24_ntr_o, 1.0)).astype(np.float32),
    }

    # Save graph link arrays separately so Stage-2 Graph Belief Propagation can propagate Stage-1 OOF probs!
    links = pd.DataFrame({
        'next_tx': next_tx,
        'prev_tx': prev_tx,
        'link_fwd': link_fwd,
        'link_bwd': link_bwd,
    })

    feat_df = pd.DataFrame(feats)
    if verbose:
        print(f"  [v2] Assembled {feat_df.shape[1]} features for {feat_df.shape[0]} rows in {time.time() - t0:.1f}s total", flush=True)
    return feat_df, links


if __name__ == '__main__':
    DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    test = pd.read_csv(f"{DATA_DIR}/test.csv")
    full = pd.concat([train[['step', 'type', 'amount', 'nameOrig', 'nameDest']],
                      test[['step', 'type', 'amount', 'nameOrig', 'nameDest']]], ignore_index=True)
    X_v2, links_v2 = build_forensic_features_v2(full, verbose=True)
    pl.from_pandas(X_v2).write_parquet(f"{DATA_DIR}/features_v2.parquet")
    pl.from_pandas(links_v2).write_parquet(f"{DATA_DIR}/graph_links_v2.parquet")
    print("Saved data/features_v2.parquet and data/graph_links_v2.parquet!", flush=True)
