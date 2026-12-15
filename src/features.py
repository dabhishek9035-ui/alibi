import time
import numpy as np
import pandas as pd
import polars as pl

TYPE_MAP = {'PAYMENT': 0, 'TRANSFER': 1, 'CASH_OUT': 2, 'CASH_IN': 3, 'DEBIT': 4}


def _window_sums_by_key(keys: np.ndarray, accts: np.ndarray, steps: np.ndarray,
                        vals_list: list[np.ndarray], w_left: int, w_right: int) -> list[np.ndarray]:
    """
    Exact O(N) vectorized window sum over [step - w_left, step + w_right] within each account.
    Requires arrays to be sorted by `keys = accts * 10000 + steps`.
    """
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


def build_forensic_features(df_full: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Builds 100% unlabeled behavioural, temporal, counterparty, pass-through,
    and multi-hop graph features over a transaction universe `df_full`
    containing columns: ['step', 'type', 'amount', 'nameOrig', 'nameDest'].
    Never touches `id` or `isFraud`, and never outputs raw `step`, `nameOrig`, or `nameDest`.
    Preserves exact input row order of `df_full`.
    """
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

    df['type_id'] = type_ids
    df['log_amt'] = log_amts.astype(np.float32)
    df['hour'] = hours
    df['day'] = days
    df['u_min'] = np.minimum(origs, dests)
    df['u_max'] = np.maximum(origs, dests)

    pl_df = pl.from_pandas(df)

    # =========================================================================
    # PILLAR 2 & 3: ACCOUNT TOPOLOGY & MULTI-MODAL COUNTERPARTY LOYALTY
    # =========================================================================
    orig_aggs = pl_df.group_by('nameOrig').agg([
        pl.len().alias('orig_n_orig'),
        pl.col('nameDest').n_unique().alias('orig_u_dest'),
        (pl.col('step').max() - pl.col('step').min()).alias('orig_orig_span'),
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
        (pl.col('step').max() - pl.col('step').min()).alias('dest_dest_span'),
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

    # Unified account table (combining as-orig and as-dest roles)
    acct_orig_ren = orig_aggs.rename({'nameOrig': 'acct'})
    acct_dest_ren = dest_aggs.rename({'nameDest': 'acct'})
    accts = acct_orig_ren.join(acct_dest_ren, on='acct', how='full', coalesce=True).with_columns([
        pl.col('orig_n_orig').fill_null(0),
        pl.col('dest_n_dest').fill_null(0),
        pl.col('orig_u_dest').fill_null(0),
        pl.col('dest_u_orig').fill_null(0),
        pl.col('orig_n_pay').fill_null(0),
        pl.col('orig_n_tr').fill_null(0),
        pl.col('orig_n_co').fill_null(0),
        pl.col('orig_n_ci').fill_null(0),
        pl.col('orig_n_deb').fill_null(0),
        pl.col('dest_n_pay_in').fill_null(0),
        pl.col('dest_n_tr_in').fill_null(0),
        pl.col('dest_n_co_in').fill_null(0),
        pl.col('dest_n_ci_in').fill_null(0),
        pl.col('dest_n_deb_in').fill_null(0),
    ]).with_columns([
        (pl.col('orig_n_orig') + pl.col('dest_n_dest')).alias('n_total'),
        (pl.min_horizontal('orig_min_s', 'dest_min_s')).alias('acct_min_s'),
        (pl.max_horizontal('orig_max_s', 'dest_max_s')).alias('acct_max_s'),
    ]).with_columns([
        (pl.col('acct_max_s') - pl.col('acct_min_s')).alias('acct_span'),
        (pl.col('orig_n_orig') / pl.col('n_total').clip(lower_bound=1)).alias('orig_role_share'),
    ])

    # Pair statistics: (nameOrig, nameDest, type_id), (nameOrig, nameDest), and undirected (u_min, u_max)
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
    # PILLAR 4: CLEAN UNCONTAMINATED PERSONAL BASELINES ("ALIBI BASELINE")
    # Clean rows = CASH_IN, DEBIT, or repeat counterparty (pair_undir_span > 24h)
    # =========================================================================
    pl_df = pl_df.with_columns([
        ((pl.col('type_id') >= 3) | (pl.col('pair_undir_span') > 24)).alias('is_clean_alibi'),
        np.sin(2.0 * np.pi * pl.col('hour') / 24.0).alias('sin_h'),
        np.cos(2.0 * np.pi * pl.col('hour') / 24.0).alias('cos_h'),
    ])

    # Account loyalty to repeat counterparties per (nameOrig, type_id)
    orig_type_stats = pl_df.group_by(['nameOrig', 'type_id']).agg([
        pl.len().alias('orig_type_cnt'),
        (pl.col('pair_undir_span') > 24).mean().alias('orig_type_loyalty'),
        (pl.col('pair_undir_cnt') > 1).mean().alias('orig_type_repeat_rate'),
        pl.col('amount').median().alias('orig_type_amt_med'),
        pl.col('amount').quantile(0.75).alias('orig_type_amt_q75'),
        pl.col('amount').quantile(0.90).alias('orig_type_amt_q90'),
        pl.col('amount').max().alias('orig_type_amt_max'),
        pl.col('log_amt').mean().alias('orig_type_log_mean'),
        pl.col('log_amt').std().fill_null(0.0).alias('orig_type_log_std'),
    ])
    pl_df = pl_df.join(orig_type_stats, on=['nameOrig', 'type_id'], how='left')

    clean_orig = pl_df.filter(pl.col('is_clean_alibi')).group_by('nameOrig').agg([
        pl.len().alias('clean_n'),
        pl.col('amount').median().alias('clean_amt_med'),
        pl.col('amount').quantile(0.25).alias('clean_amt_q25'),
        pl.col('amount').quantile(0.75).alias('clean_amt_q75'),
        pl.col('amount').quantile(0.90).alias('clean_amt_q90'),
        pl.col('amount').max().alias('clean_amt_max'),
        pl.col('log_amt').mean().alias('clean_log_mean'),
        pl.col('log_amt').std().fill_null(0.0).alias('clean_log_std'),
        pl.col('sin_h').mean().alias('clean_sin_h'),
        pl.col('cos_h').mean().alias('clean_cos_h'),
    ])
    pl_df = pl_df.join(clean_orig, on='nameOrig', how='left')

    # Clean exact hour density within +-1 hour per nameOrig!
    clean_rows = pl_df.filter(pl.col('is_clean_alibi')).select(['nameOrig', 'hour'])
    # Expand each clean row to hour-1, hour, hour+1 (mod 24)
    h_m1 = clean_rows.with_columns(((pl.col('hour').cast(pl.Int16) - 1) % 24).cast(pl.Int8).alias('hour'))
    h_p1 = clean_rows.with_columns(((pl.col('hour').cast(pl.Int16) + 1) % 24).cast(pl.Int8).alias('hour'))
    # Count distinct clean transactions near hour: build 24-bin histogram per nameOrig
    clean_h_exact = clean_rows.group_by(['nameOrig', 'hour']).len().rename({'len': 'c_h0'})
    clean_h_m1 = h_m1.group_by(['nameOrig', 'hour']).len().rename({'len': 'c_hm1'})
    clean_h_p1 = h_p1.group_by(['nameOrig', 'hour']).len().rename({'len': 'c_hp1'})
    pl_df = (
        pl_df
        .join(clean_h_exact, on=['nameOrig', 'hour'], how='left')
        .join(clean_h_m1, on=['nameOrig', 'hour'], how='left')
        .join(clean_h_p1, on=['nameOrig', 'hour'], how='left')
        .with_columns([
            pl.col('c_h0').fill_null(0),
            pl.col('c_hm1').fill_null(0),
            pl.col('c_hp1').fill_null(0),
        ])
    )

    # Also compute overall hour circular stats for accounts with few clean rows
    all_h_orig = pl_df.group_by('nameOrig').agg([
        pl.col('sin_h').mean().alias('all_sin_h'),
        pl.col('cos_h').mean().alias('all_cos_h'),
    ])
    pl_df = pl_df.join(all_h_orig, on='nameOrig', how='left')

    # Join unified account summaries for BOTH nameOrig and nameDest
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

    if verbose:
        print(f"  [Features] Pillars 1-4 built in {time.time() - t0:.1f}s")

    # =========================================================================
    # PILLAR 6 & 7: 1-TO-1 PASS-THROUGH MATCHING & MULTI-HOP LAYERING GRAPH
    # =========================================================================
    t1 = time.time()
    work_pd = pl_df.select([
        'row_id', 'step', 'type_id', 'amount', 'nameOrig', 'nameDest',
        'pair_undir_span', 'pair_undir_cnt', 'orig_n_total', 'dest_n_total'
    ]).to_pandas()

    tr_in = work_pd[work_pd['type_id'] == 1][
        ['row_id', 'step', 'amount', 'nameOrig', 'nameDest', 'pair_undir_span', 'pair_undir_cnt']
    ].rename(columns={
        'row_id': 'in_rid', 'step': 'in_step', 'amount': 'in_amt',
        'nameOrig': 'sender', 'nameDest': 'acct',
        'pair_undir_span': 'in_pspan', 'pair_undir_cnt': 'in_pcnt'
    })

    tc_out = work_pd[work_pd['type_id'].isin([1, 2])][
        ['row_id', 'step', 'type_id', 'amount', 'nameOrig', 'nameDest', 'pair_undir_span', 'pair_undir_cnt']
    ].rename(columns={
        'row_id': 'out_rid', 'step': 'out_step', 'type_id': 'out_type', 'amount': 'out_amt',
        'nameOrig': 'acct', 'nameDest': 'receiver',
        'pair_undir_span': 'out_pspan', 'pair_undir_cnt': 'out_pcnt'
    })

    cand = tr_in.merge(tc_out, on='acct', how='inner')
    cand['dt'] = cand['out_step'] - cand['in_step']
    cand = cand[(cand['dt'] >= 0) & (cand['dt'] <= 48)].copy()
    cand['ratio'] = cand['out_amt'] / cand['in_amt']
    cand = cand[(cand['ratio'] >= 0.75) & (cand['ratio'] <= 1.03)].copy()
    cand['in_new'] = (cand['in_pspan'] <= 24).astype(np.int8)
    cand['out_new'] = (cand['out_pspan'] <= 24).astype(np.int8)
    cand['both_new'] = (cand['in_new'] & cand['out_new']).astype(np.int8)
    # Ideal mule pass-through ratio is in [0.90, 0.998], center ~0.955
    cand['ratio_err'] = np.abs(cand['ratio'] - 0.955) + 0.002 * cand['dt'] - 0.5 * cand['both_new'] - 0.2 * (cand['in_new'] | cand['out_new'])

    # A) Unrestricted best forward match per incoming TRANSFER (`in_rid`)
    cand_sorted = cand.sort_values('ratio_err')
    best_fwd = cand_sorted.drop_duplicates('in_rid')
    fwd_cnt = cand.groupby('in_rid').size()
    fwd_new_cnt = cand[cand['both_new'] == 1].groupby('in_rid').size()

    pt_fwd_ratio = np.full(n, -1.0, dtype=np.float32)
    pt_fwd_dt = np.full(n, -1.0, dtype=np.float32)
    pt_fwd_both_new = np.zeros(n, dtype=np.int8)
    pt_fwd_out_new = np.zeros(n, dtype=np.int8)
    pt_fwd_out_type = np.full(n, -1, dtype=np.int8)
    pt_fwd_cnt = np.zeros(n, dtype=np.int16)
    pt_fwd_new_cnt = np.zeros(n, dtype=np.int16)

    in_rids = best_fwd['in_rid'].values
    pt_fwd_ratio[in_rids] = best_fwd['ratio'].values.astype(np.float32)
    pt_fwd_dt[in_rids] = best_fwd['dt'].values.astype(np.float32)
    pt_fwd_both_new[in_rids] = best_fwd['both_new'].values
    pt_fwd_out_new[in_rids] = best_fwd['out_new'].values
    pt_fwd_out_type[in_rids] = best_fwd['out_type'].values
    pt_fwd_cnt[fwd_cnt.index.values] = fwd_cnt.values.astype(np.int16)
    pt_fwd_new_cnt[fwd_new_cnt.index.values] = fwd_new_cnt.values.astype(np.int16)

    # B) Unrestricted best backward match per outgoing TRANSFER/CASH_OUT (`out_rid`)
    best_bwd = cand_sorted.drop_duplicates('out_rid')
    bwd_cnt = cand.groupby('out_rid').size()
    bwd_new_cnt = cand[cand['both_new'] == 1].groupby('out_rid').size()

    pt_bwd_ratio = np.full(n, -1.0, dtype=np.float32)
    pt_bwd_dt = np.full(n, -1.0, dtype=np.float32)
    pt_bwd_both_new = np.zeros(n, dtype=np.int8)
    pt_bwd_in_new = np.zeros(n, dtype=np.int8)
    pt_bwd_cnt = np.zeros(n, dtype=np.int16)
    pt_bwd_new_cnt = np.zeros(n, dtype=np.int16)

    out_rids = best_bwd['out_rid'].values
    pt_bwd_ratio[out_rids] = best_bwd['ratio'].values.astype(np.float32)
    pt_bwd_dt[out_rids] = best_bwd['dt'].values.astype(np.float32)
    pt_bwd_both_new[out_rids] = best_bwd['both_new'].values
    pt_bwd_in_new[out_rids] = best_bwd['in_new'].values
    pt_bwd_cnt[bwd_cnt.index.values] = bwd_cnt.values.astype(np.int16)
    pt_bwd_new_cnt[bwd_new_cnt.index.values] = bwd_new_cnt.values.astype(np.int16)

    # C) Strict 1-to-1 Greedy Bipartite Pass-Through Matching (ratio in [0.85, 1.005])
    strict_cand = cand[(cand['ratio'] >= 0.85) & (cand['ratio'] <= 1.005)].sort_values('ratio_err')
    used_in = set()
    used_out = set()
    matched_in_rids = []
    matched_out_rids = []
    matched_ratios = []
    matched_dts = []
    matched_accts = []
    matched_both_new = []

    for ir, orid, rat, dt_v, ac, bn in zip(
        strict_cand['in_rid'].values,
        strict_cand['out_rid'].values,
        strict_cand['ratio'].values,
        strict_cand['dt'].values,
        strict_cand['acct'].values,
        strict_cand['both_new'].values,
    ):
        if ir not in used_in and orid not in used_out:
            used_in.add(ir)
            used_out.add(orid)
            matched_in_rids.append(ir)
            matched_out_rids.append(orid)
            matched_ratios.append(rat)
            matched_dts.append(dt_v)
            matched_accts.append(ac)
            matched_both_new.append(bn)

    matched_in_rids = np.array(matched_in_rids, dtype=np.int32)
    matched_out_rids = np.array(matched_out_rids, dtype=np.int32)
    matched_ratios = np.array(matched_ratios, dtype=np.float32)
    matched_dts = np.array(matched_dts, dtype=np.float32)
    matched_accts = np.array(matched_accts, dtype=np.int64)
    matched_both_new = np.array(matched_both_new, dtype=np.int8)

    m1_fwd_ratio = np.full(n, -1.0, dtype=np.float32)
    m1_fwd_dt = np.full(n, -1.0, dtype=np.float32)
    m1_fwd_bn = np.zeros(n, dtype=np.int8)
    m1_bwd_ratio = np.full(n, -1.0, dtype=np.float32)
    m1_bwd_dt = np.full(n, -1.0, dtype=np.float32)
    m1_bwd_bn = np.zeros(n, dtype=np.int8)

    m1_fwd_ratio[matched_in_rids] = matched_ratios
    m1_fwd_dt[matched_in_rids] = matched_dts
    m1_fwd_bn[matched_in_rids] = matched_both_new

    m1_bwd_ratio[matched_out_rids] = matched_ratios
    m1_bwd_dt[matched_out_rids] = matched_dts
    m1_bwd_bn[matched_out_rids] = matched_both_new

    # Account Structural Mule Reputation (30-day unlabeled pass-through count on new-pair edges!)
    new_mule_accts = matched_accts[matched_both_new == 1]
    mule_vc = pd.Series(new_mule_accts).value_counts()
    all_mule_vc = pd.Series(matched_accts).value_counts()

    orig_mule_pt_cnt = pd.Series(origs).map(mule_vc).fillna(0).values.astype(np.float32)
    dest_mule_pt_cnt = pd.Series(dests).map(mule_vc).fillna(0).values.astype(np.float32)
    orig_all_pt_cnt = pd.Series(origs).map(all_mule_vc).fillna(0).values.astype(np.float32)
    dest_all_pt_cnt = pd.Series(dests).map(all_mule_vc).fillna(0).values.astype(np.float32)

    # Multi-Hop Chain Propagation along 1-to-1 matched edges: in_rid -> out_rid!
    # Notice: if tx `a` (TRANSFER u->v) is matched to tx `b` (TRANSFER v->w), and `b` is ALSO an `in_rid` matched to `c` (CASH_OUT w->agent),
    # then next_tx[a] = b and next_tx[b] = c!
    next_tx = np.full(n, -1, dtype=np.int32)
    prev_tx = np.full(n, -1, dtype=np.int32)
    next_tx[matched_in_rids] = matched_out_rids
    prev_tx[matched_out_rids] = matched_in_rids

    chain_fwd_hops = np.zeros(n, dtype=np.int8)
    chain_bwd_hops = np.zeros(n, dtype=np.int8)
    chain_end_cashout = np.zeros(n, dtype=np.int8)
    chain_max_mule = np.maximum(orig_mule_pt_cnt, dest_mule_pt_cnt).copy()
    chain_min_acct_tot = np.minimum(work_pd['orig_n_total'].values, work_pd['dest_n_total'].values).astype(np.float32)

    # Propagate up to 5 hops forward and backward
    cur_f = next_tx.copy()
    for hop in range(1, 6):
        valid = cur_f >= 0
        if not np.any(valid):
            break
        chain_fwd_hops[valid] = hop
        valid_targets = cur_f[valid]
        chain_end_cashout[valid] = (type_ids[valid_targets] == 2).astype(np.int8)
        chain_max_mule[valid] = np.maximum(chain_max_mule[valid], np.maximum(orig_mule_pt_cnt[valid_targets], dest_mule_pt_cnt[valid_targets]))
        chain_min_acct_tot[valid] = np.minimum(chain_min_acct_tot[valid], chain_min_acct_tot[valid_targets])
        cur_f[valid] = next_tx[valid_targets]

    cur_b = prev_tx.copy()
    for hop in range(1, 6):
        valid = cur_b >= 0
        if not np.any(valid):
            break
        chain_bwd_hops[valid] = hop
        valid_sources = cur_b[valid]
        chain_max_mule[valid] = np.maximum(chain_max_mule[valid], np.maximum(orig_mule_pt_cnt[valid_sources], dest_mule_pt_cnt[valid_sources]))
        chain_min_acct_tot[valid] = np.minimum(chain_min_acct_tot[valid], chain_min_acct_tot[valid_sources])
        cur_b[valid] = prev_tx[valid_sources]

    if verbose:
        print(f"  [Features] Pillars 6-7 (Pass-Through & Multi-Hop Graph) built in {time.time() - t1:.1f}s "
              f"(1-to-1 matched={len(matched_in_rids)}, new-pair mules={(mule_vc >= 2).sum()})")

    # =========================================================================
    # PILLAR 5 & 8: VECTORIZED MULTI-SCALE SLIDING WINDOWS, BURST CADENCE,
    # SPLIT/AGGREGATE FLOW CONSERVATION & EPISODE SPILLOVER
    # =========================================================================
    t2 = time.time()
    p_df = pl_df.to_pandas()  # already sorted by row_id (0..n-1)
    pspan = p_df['pair_undir_span'].values
    is_new_pair = (pspan <= 24).astype(np.float64)
    is_pay = (type_ids == 0).astype(np.float64)
    is_tr = (type_ids == 1).astype(np.float64)
    is_co = (type_ids == 2).astype(np.float64)
    is_ci = (type_ids == 3).astype(np.float64)
    is_deb = (type_ids == 4).astype(np.float64)
    is_tc = ((type_ids == 1) | (type_ids == 2)).astype(np.float64)
    is_micro12 = ((type_ids == 0) & (amts < 12.0)).astype(np.float64)
    is_micro15 = ((type_ids == 0) & (amts < 15.0)).astype(np.float64)
    is_new_pay = is_pay * is_new_pair
    is_new_tr = is_tr * is_new_pair
    is_new_co = is_co * is_new_pair
    is_new_tc = is_tc * is_new_pair

    # Indicator that this outgoing TRANSFER hits a strong mule / matched pass-through / ephemeral sink!
    dest_tot_arr = p_df['dest_n_total'].values
    is_mule_hit_tr = (
        (type_ids == 1) & (is_new_pair > 0.5) &
        ((dest_tot_arr <= 6) | (m1_fwd_bn == 1) | (dest_mule_pt_cnt >= 2))
    ).astype(np.float64)

    # --- Sort by (nameOrig, step) for ultra-fast O(N) outgoing sliding windows ---
    order_orig = np.lexsort((steps, origs))
    inv_orig = np.empty(n, dtype=np.int32)
    inv_orig[order_orig] = np.arange(n, dtype=np.int32)

    o_accts = origs[order_orig]
    o_steps = steps[order_orig]
    o_keys = o_accts * 10000 + o_steps

    # Inter-arrival times on nameOrig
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
    np_s = is_new_pair[order_orig]
    npay_s = is_new_pay[order_orig]
    ntr_s = is_new_tr[order_orig]
    nco_s = is_new_co[order_orig]
    ntc_s = is_new_tc[order_orig]
    m12_s = is_micro12[order_orig]
    m15_s = is_micro15[order_orig]
    mhit_s = is_mule_hit_tr[order_orig]
    ntc_amt_s = ntc_s * amts_s
    ntr_amt_s = ntr_s * amts_s
    ntr_amt2_s = ntr_s * (amts_s ** 2)

    # Exact same step [0, 0]
    w0_all, w0_pay, w0_tr, w0_co, w0_np = _window_sums_by_key(
        o_keys, o_accts, o_steps, [ones_s, pay_s, tr_s, co_s, np_s], 0, 0
    )
    # Tight 3-hour centered [-1, +1] (Payroll vs Structuring!)
    w1_tr, w1_pay, w1_npay, w1_m15 = _window_sums_by_key(
        o_keys, o_accts, o_steps, [tr_s, pay_s, npay_s, m15_s], 1, 1
    )
    # Centered [-3, +3] (7-hour burst window: Testing Bursts & ATO!)
    w3_all, w3_pay, w3_npay, w3_m12, w3_m15, w3_tr, w3_ntr, w3_co, w3_nco, w3_mhit = _window_sums_by_key(
        o_keys, o_accts, o_steps,
        [ones_s, pay_s, npay_s, m12_s, m15_s, tr_s, ntr_s, co_s, nco_s, mhit_s], 3, 3
    )
    # Centered [-6, +6] (13-hour episode window!)
    w6_all, w6_pay, w6_npay, w6_m15, w6_tr, w6_ntr, w6_co, w6_ntc_amt, w6_mhit = _window_sums_by_key(
        o_keys, o_accts, o_steps,
        [ones_s, pay_s, npay_s, m15_s, tr_s, ntr_s, co_s, ntc_amt_s, mhit_s], 6, 6
    )
    # Centered [-12, +12] (25-hour Structuring & Split-Flow window!)
    w12_all, w12_tr, w12_ntr, w12_ntr_amt, w12_ntr_amt2, w12_ntc_amt, w12_mhit = _window_sums_by_key(
        o_keys, o_accts, o_steps,
        [ones_s, tr_s, ntr_s, ntr_amt_s, ntr_amt2_s, ntc_amt_s, mhit_s], 12, 12
    )
    # Centered [-24, +24] (49-hour window!)
    w24_tr, w24_ntr, w24_ntr_amt, w24_ntr_amt2, w24_ntc_amt, w24_mhit = _window_sums_by_key(
        o_keys, o_accts, o_steps,
        [tr_s, ntr_s, ntr_amt_s, ntr_amt2_s, ntc_amt_s, mhit_s], 24, 24
    )
    # Causal backward windows [-6, 0], [-24, 0], [-72, 0] and forward [0, +6], [0, +24]
    b6_all, b6_amt, b6_ci_amt = _window_sums_by_key(
        o_keys, o_accts, o_steps, [ones_s, amts_s, ci_s * amts_s], 6, 0
    )
    b24_all, b24_amt, b24_ci_amt = _window_sums_by_key(
        o_keys, o_accts, o_steps, [ones_s, amts_s, ci_s * amts_s], 24, 0
    )
    b72_all, b72_amt = _window_sums_by_key(
        o_keys, o_accts, o_steps, [ones_s, amts_s], 72, 0
    )
    f6_all, f6_amt = _window_sums_by_key(
        o_keys, o_accts, o_steps, [ones_s, amts_s], 0, 6
    )
    f24_all, f24_amt = _window_sums_by_key(
        o_keys, o_accts, o_steps, [ones_s, amts_s], 0, 24
    )

    # Also compute exact min/max PAYMENT amount in [-4, +4] per nameOrig for Testing Burst max/min ratio!
    pay_only_pl = pl.DataFrame({
        'nameOrig': origs[type_ids == 0],
        'step': steps[type_ids == 0],
        'amount': amts[type_ids == 0],
    })
    pay_step_mm = pay_only_pl.group_by(['nameOrig', 'step']).agg([
        pl.col('amount').min().alias('s_min'),
        pl.col('amount').max().alias('s_max'),
    ])
    # Self-join within +-4 steps on (nameOrig, step) (compact: ~350k distinct pairs -> fast!)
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

    # Also compute max single-step TRANSFER count in [-12, +12] per nameOrig (Payroll vs Structuring!)
    tr_only_pl = pl.DataFrame({
        'nameOrig': origs[type_ids == 1],
        'step': steps[type_ids == 1],
        'amount': amts[type_ids == 1],
    })
    tr_step_agg = tr_only_pl.group_by(['nameOrig', 'step']).agg([
        pl.len().alias('s_tr_cnt'),
    ])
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

    # --- Sort by (nameDest, step) for incoming velocity & split/aggregate flow conservation ---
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

    d_tr_s = is_tr[order_dest]
    d_ntr_s = is_new_tr[order_dest]
    d_ntr_amt_s = d_ntr_s * amts[order_dest]
    d_tr_amt_s = d_tr_s * amts[order_dest]

    dw0_all, dw6_all, dw24_all = (
        _window_sums_by_key(d_keys, d_accts, d_steps, [ones_s], 0, 0)[0],
        _window_sums_by_key(d_keys, d_accts, d_steps, [ones_s], 6, 6)[0],
        _window_sums_by_key(d_keys, d_accts, d_steps, [ones_s], 24, 24)[0],
    )
    dw12_ntr, dw12_ntr_amt, dw12_tr_amt = _window_sums_by_key(
        d_keys, d_accts, d_steps, [d_ntr_s, d_ntr_amt_s, d_tr_amt_s], 12, 12
    )

    # Cross-role flow conservation!
    # 1) For `nameOrig` (acting as potential mule cashing out/forwarding at `step`):
    #    How much new-pair TRANSFER volume arrived INTO `nameOrig` in `[step - 24, step]` and `[step - 12, step + 2]`?
    orig_probe_keys_low24 = origs * 10000 + (steps - 24)
    orig_probe_keys_hi0 = origs * 10000 + steps
    L_in24 = np.searchsorted(d_keys, orig_probe_keys_low24, side='left')
    R_in24 = np.searchsorted(d_keys, orig_probe_keys_hi0, side='right')

    orig_probe_keys_low12 = origs * 10000 + (steps - 12)
    orig_probe_keys_hi12 = origs * 10000 + (steps + 12)
    L_in12 = np.searchsorted(d_keys, orig_probe_keys_low12, side='left')
    R_in12 = np.searchsorted(d_keys, orig_probe_keys_hi12, side='right')

    cs_d_ntr_amt = np.concatenate(([0.0], np.cumsum(d_ntr_amt_s)))
    cs_d_tr_amt = np.concatenate(([0.0], np.cumsum(d_tr_amt_s)))
    cs_d_ntr_cnt = np.concatenate(([0.0], np.cumsum(d_ntr_s)))

    orig_in_ntr_amt_b24 = (cs_d_ntr_amt[R_in24] - cs_d_ntr_amt[L_in24]).astype(np.float32)
    orig_in_tr_amt_b24 = (cs_d_tr_amt[R_in24] - cs_d_tr_amt[L_in24]).astype(np.float32)
    orig_in_ntr_amt_w12 = (cs_d_ntr_amt[R_in12] - cs_d_ntr_amt[L_in12]).astype(np.float32)
    orig_in_ntr_cnt_w12 = (cs_d_ntr_cnt[R_in12] - cs_d_ntr_cnt[L_in12]).astype(np.float32)

    # 2) For `nameDest` (acting as potential mule receiving TRANSFER at `step`):
    #    How much new-pair TRANSFER/CASH_OUT volume went OUT OF `nameDest` in `[step, step + 24]` and `[step - 12, step + 12]`?
    dest_probe_low0 = dests * 10000 + steps
    dest_probe_hi24 = dests * 10000 + (steps + 24)
    L_out24 = np.searchsorted(o_keys, dest_probe_low0, side='left')
    R_out24 = np.searchsorted(o_keys, dest_probe_hi24, side='right')

    dest_probe_low12 = dests * 10000 + (steps - 12)
    dest_probe_hi12 = dests * 10000 + (steps + 12)
    L_out12 = np.searchsorted(o_keys, dest_probe_low12, side='left')
    R_out12 = np.searchsorted(o_keys, dest_probe_hi12, side='right')

    cs_o_ntc_amt = np.concatenate(([0.0], np.cumsum(ntc_amt_s)))
    cs_o_tc_amt = np.concatenate(([0.0], np.cumsum(tc_s * amts_s)))
    cs_o_ntc_cnt = np.concatenate(([0.0], np.cumsum(ntc_s)))

    dest_out_ntc_amt_f24 = (cs_o_ntc_amt[R_out24] - cs_o_ntc_amt[L_out24]).astype(np.float32)
    dest_out_tc_amt_f24 = (cs_o_tc_amt[R_out24] - cs_o_tc_amt[L_out24]).astype(np.float32)
    dest_out_ntc_amt_w12 = (cs_o_ntc_amt[R_out12] - cs_o_ntc_amt[L_out12]).astype(np.float32)
    dest_out_ntc_cnt_w12 = (cs_o_ntc_cnt[R_out12] - cs_o_ntc_cnt[L_out12]).astype(np.float32)

    # Also how much new-pair TRANSFER volume arrived INTO `nameDest` in `[step - 12, step + 12]` ( already `dw12_ntr_amt[inv_dest]`!)
    dest_in_ntr_amt_w12 = dw12_ntr_amt[inv_dest]

    # Exact inter-arrival time on same undirected pair (u_min, u_max)
    u_min_arr = p_df['u_min'].values
    u_max_arr = p_df['u_max'].values
    order_pair = np.lexsort((steps, u_max_arr, u_min_arr))
    inv_pair = np.empty(n, dtype=np.int32)
    inv_pair[order_pair] = np.arange(n, dtype=np.int32)
    p_u1 = u_min_arr[order_pair]
    p_u2 = u_max_arr[order_pair]
    p_st = steps[order_pair]
    same_p = (p_u1[1:] == p_u1[:-1]) & (p_u2[1:] == p_u2[:-1])
    dt_prev_pair = np.full(n, 9999.0, dtype=np.float32)
    dt_next_pair = np.full(n, 9999.0, dtype=np.float32)
    dt_prev_pair[1:][same_p] = (p_st[1:][same_p] - p_st[:-1][same_p]).astype(np.float32)
    dt_next_pair[:-1][same_p] = (p_st[1:][same_p] - p_st[:-1][same_p]).astype(np.float32)
    dt_prev_pair = dt_prev_pair[inv_pair]
    dt_next_pair = dt_next_pair[inv_pair]
    dt_nearest_pair = np.minimum(dt_prev_pair, dt_next_pair)

    if verbose:
        print(f"  [Features] Pillars 5 & 8 (Sliding Windows & Split Flow) built in {time.time() - t2:.1f}s")

    # =========================================================================
    # ASSEMBLE FINAL DENSE FLOAT32 FEATURE MATRIX
    # =========================================================================
    t3 = time.time()
    eps = 1e-5

    # Clean baseline fallbacks when an account has 0 clean rows (e.g., ephemeral mule!)
    clean_n = p_df['clean_n'].fillna(0).values.astype(np.float32)
    clean_med = p_df['clean_amt_med'].fillna(p_df['orig_amt_med_all']).values.astype(np.float32)
    clean_q25 = p_df['clean_amt_q25'].fillna(p_df['orig_amt_q25_all']).values.astype(np.float32)
    clean_q75 = p_df['clean_amt_q75'].fillna(p_df['orig_amt_q75_all']).values.astype(np.float32)
    clean_q90 = p_df['clean_amt_q90'].fillna(p_df['orig_amt_q90_all']).values.astype(np.float32)
    clean_max = p_df['clean_amt_max'].fillna(p_df['orig_amt_max_all']).values.astype(np.float32)
    clean_lmean = p_df['clean_log_mean'].fillna(p_df['orig_log_mean_all']).values.astype(np.float32)
    clean_lstd = p_df['clean_log_std'].fillna(p_df['orig_log_std_all']).values.astype(np.float32)

    csin = p_df['clean_sin_h'].fillna(p_df['all_sin_h']).values.astype(np.float64)
    ccos = p_df['clean_cos_h'].fillna(p_df['all_cos_h']).values.astype(np.float64)
    clean_R = np.sqrt(csin ** 2 + ccos ** 2).astype(np.float32)
    clean_angle = np.arctan2(csin, ccos)
    tx_angle = 2.0 * np.pi * hours.astype(np.float64) / 24.0
    ang_diff = np.abs(tx_angle - clean_angle)
    circ_dist = (np.minimum(ang_diff, 2.0 * np.pi - ang_diff) * 24.0 / (2.0 * np.pi)).astype(np.float32)

    # Exact +-1h clean activity density
    c_h0 = p_df['c_h0'].values.astype(np.float32)
    c_h_pm1 = (p_df['c_h0'].values + p_df['c_hm1'].values + p_df['c_hp1'].values).astype(np.float32)
    # Subtract self if current row is in clean_alibi so there is zero self-inclusion bias!
    is_clean_arr = p_df['is_clean_alibi'].values.astype(np.float32)
    c_h0_loo = np.maximum(c_h0 - is_clean_arr, 0.0)
    c_h_pm1_loo = np.maximum(c_h_pm1 - is_clean_arr * 3.0 if False else np.maximum(c_h_pm1 - is_clean_arr, 0.0), 0.0)
    clean_n_loo = np.maximum(clean_n - is_clean_arr, 0.0)
    clean_h0_frac = c_h0_loo / (clean_n_loo + 1.0)
    clean_h_pm1_frac = c_h_pm1_loo / (clean_n_loo + 1.0)

    # Unpack orig-ordered window arrays back to original row order (`inv_orig`)
    w0_all_o = w0_all[inv_orig]
    w0_pay_o = w0_pay[inv_orig]
    w0_tr_o = w0_tr[inv_orig]
    w0_co_o = w0_co[inv_orig]
    w0_np_o = w0_np[inv_orig]

    w1_tr_o = w1_tr[inv_orig]
    w1_pay_o = w1_pay[inv_orig]
    w1_npay_o = w1_npay[inv_orig]
    w1_m15_o = w1_m15[inv_orig]

    w3_all_o = w3_all[inv_orig]
    w3_pay_o = w3_pay[inv_orig]
    w3_npay_o = w3_npay[inv_orig]
    w3_m12_o = w3_m12[inv_orig]
    w3_m15_o = w3_m15[inv_orig]
    w3_tr_o = w3_tr[inv_orig]
    w3_ntr_o = w3_ntr[inv_orig]
    w3_co_o = w3_co[inv_orig]
    w3_nco_o = w3_nco[inv_orig]
    w3_mhit_o = w3_mhit[inv_orig]

    w6_all_o = w6_all[inv_orig]
    w6_pay_o = w6_pay[inv_orig]
    w6_npay_o = w6_npay[inv_orig]
    w6_m15_o = w6_m15[inv_orig]
    w6_tr_o = w6_tr[inv_orig]
    w6_ntr_o = w6_ntr[inv_orig]
    w6_co_o = w6_co[inv_orig]
    w6_ntc_amt_o = w6_ntc_amt[inv_orig]
    w6_mhit_o = w6_mhit[inv_orig]

    w12_all_o = w12_all[inv_orig]
    w12_tr_o = w12_tr[inv_orig]
    w12_ntr_o = w12_ntr[inv_orig]
    w12_ntr_amt_o = w12_ntr_amt[inv_orig]
    w12_ntr_amt2_o = w12_ntr_amt2[inv_orig]
    w12_ntc_amt_o = w12_ntc_amt[inv_orig]
    w12_mhit_o = w12_mhit[inv_orig]

    w24_tr_o = w24_tr[inv_orig]
    w24_ntr_o = w24_ntr[inv_orig]
    w24_ntr_amt_o = w24_ntr_amt[inv_orig]
    w24_ntr_amt2_o = w24_ntr_amt2[inv_orig]
    w24_ntc_amt_o = w24_ntc_amt[inv_orig]
    w24_mhit_o = w24_mhit[inv_orig]

    # Amount mean & CV of new-pair TRANSFERs in [-12, +12] and [-24, +24] (Structuring signature!)
    w12_ntr_mean = w12_ntr_amt_o / np.maximum(w12_ntr_o, 1.0)
    w12_ntr_var = np.maximum(w12_ntr_amt2_o / np.maximum(w12_ntr_o, 1.0) - w12_ntr_mean ** 2, 0.0)
    w12_ntr_cv = np.where(w12_ntr_o >= 2, np.sqrt(w12_ntr_var) / (w12_ntr_mean + eps), -1.0).astype(np.float32)

    w24_ntr_mean = w24_ntr_amt_o / np.maximum(w24_ntr_o, 1.0)
    w24_ntr_var = np.maximum(w24_ntr_amt2_o / np.maximum(w24_ntr_o, 1.0) - w24_ntr_mean ** 2, 0.0)
    w24_ntr_cv = np.where(w24_ntr_o >= 2, np.sqrt(w24_ntr_var) / (w24_ntr_mean + eps), -1.0).astype(np.float32)

    # Split/Aggregate Mule Flow Conservation Ratios!
    # For outgoing tx (by nameOrig): total new-pair outgoing TC in w12 / total new-pair incoming TR into nameOrig in w12
    orig_split_flow_ratio_w12 = np.where(
        orig_in_ntr_amt_w12 > 1.0,
        w12_ntc_amt_o / (orig_in_ntr_amt_w12 + eps),
        -1.0
    ).astype(np.float32)
    orig_bwd_in_to_amt_ratio = np.where(
        orig_in_ntr_amt_b24 > 1.0,
        amts.astype(np.float32) / (orig_in_ntr_amt_b24 + eps),
        -1.0
    ).astype(np.float32)

    # For incoming TRANSFER (into nameDest): total new-pair outgoing TC from nameDest in w12 / total new-pair incoming TR into nameDest in w12
    dest_split_flow_ratio_w12 = np.where(
        dest_in_ntr_amt_w12 > 1.0,
        dest_out_ntc_amt_w12 / (dest_in_ntr_amt_w12 + eps),
        -1.0
    ).astype(np.float32)
    dest_fwd_out_to_amt_ratio = np.where(
        amts > 1.0,
        dest_out_ntc_amt_f24 / (amts.astype(np.float32) + eps),
        -1.0
    ).astype(np.float32)

    orig_tot = p_df['orig_n_total'].values.astype(np.float32)
    dest_tot = p_df['dest_n_total'].values.astype(np.float32)
    orig_type_med = p_df['orig_type_amt_med'].values.astype(np.float32)
    orig_type_lmean = p_df['orig_type_log_mean'].values.astype(np.float32)
    orig_type_lstd = p_df['orig_type_log_std'].values.astype(np.float32)
    dest_med_in = p_df['dest_amt_med_in'].fillna(amts.mean()).values.astype(np.float32)

    feats = {
        # --- Pillar 1: Type, Scale & Cyclical Time ---
        'type_id': type_ids,
        'amount': amts.astype(np.float32),
        'log_amt': log_amts.astype(np.float32),
        'is_micro_12': (amts < 12.0).astype(np.int8),
        'is_micro_15': (amts < 15.0).astype(np.int8),
        'hour': hours,
        'sin_h': p_df['sin_h'].values.astype(np.float32),
        'cos_h': p_df['cos_h'].values.astype(np.float32),
        'is_biz_hour': ((hours >= 9) & (hours <= 14)).astype(np.int8),
        'dist_sim_start': np.minimum(steps - min_step, 72).astype(np.float32),
        'dist_sim_end': np.minimum(max_step - steps, 72).astype(np.float32),

        # --- Pillar 2: Account Topology & Role Signatures ---
        'orig_n_total': orig_tot,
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
        'orig_is_ephem_le6': (orig_tot <= 6).astype(np.int8),

        'dest_n_total': dest_tot,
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
        'dest_is_ephem_le6': (dest_tot <= 6).astype(np.int8),
        'dest_is_sink1': ((dest_tot == 1) & (p_df['dest_n_as_orig'].values == 0)).astype(np.int8),

        # --- Pillar 3: Multi-Modal Counterparty "Alibi" Features ---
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
        'dt_nearest_pair': dt_nearest_pair,
        'orig_type_cnt': p_df['orig_type_cnt'].values.astype(np.float32),
        'orig_type_loyalty': p_df['orig_type_loyalty'].values.astype(np.float32),
        'orig_type_repeat_rate': p_df['orig_type_repeat_rate'].values.astype(np.float32),
        'loyalty_broken_anom': (is_new_pair * p_df['orig_type_loyalty'].values).astype(np.float32),

        # --- Pillar 4: Personal Clean Baselines & Rhythm Anomalies ---
        'clean_n': clean_n,
        'clean_amt_med': clean_med,
        'amt_to_clean_med': (amts / (clean_med + eps)).astype(np.float32),
        'amt_to_clean_q75': (amts / (clean_q75 + eps)).astype(np.float32),
        'amt_to_clean_q90': (amts / (clean_q90 + eps)).astype(np.float32),
        'amt_to_clean_max': (amts / (clean_max + eps)).astype(np.float32),
        'log_amt_z_clean': ((log_amts - clean_lmean) / (clean_lstd + 0.1)).astype(np.float32),
        'amt_to_orig_type_med': (amts / (orig_type_med + eps)).astype(np.float32),
        'amt_to_orig_type_max': (amts / (p_df['orig_type_amt_max'].values + eps)).astype(np.float32),
        'log_amt_z_orig_type': ((log_amts - orig_type_lmean) / (orig_type_lstd + 0.1)).astype(np.float32),
        'amt_to_dest_med': (amts / (dest_med_in + eps)).astype(np.float32),
        'amt_to_pair_med': (amts / (p_df['pair_dir_amt_med'].values + eps)).astype(np.float32),
        'clean_hour_R': clean_R,
        'orig_hour_circ_dist': circ_dist,
        'orig_hour_weighted_dist': (circ_dist * clean_R).astype(np.float32),
        'clean_h0_frac': clean_h0_frac,
        'clean_h_pm1_frac': clean_h_pm1_frac,
        'clean_h_pm1_cnt_loo': c_h_pm1_loo,

        # --- Pillar 5: Multi-Scale Velocity, Testing Bursts, Structuring vs Payroll ---
        'dt_prev_orig': dt_prev_orig,
        'dt_next_orig': dt_next_orig,
        'dt_prev_dest': dt_prev_dest,
        'dt_next_dest': dt_next_dest,
        'w0_orig_all': w0_all_o,
        'w0_orig_pay': w0_pay_o,
        'w0_orig_tr': w0_tr_o,
        'w0_orig_co': w0_co_o,
        'w0_orig_np': w0_np_o,
        'w1_orig_tr': w1_tr_o,
        'w1_orig_pay': w1_pay_o,
        'w1_orig_npay': w1_npay_o,
        'w1_orig_m15': w1_m15_o,
        'w3_orig_all': w3_all_o,
        'w3_orig_pay': w3_pay_o,
        'w3_orig_npay': w3_npay_o,
        'w3_orig_m12': w3_m12_o,
        'w3_orig_m15': w3_m15_o,
        'w3_orig_tr': w3_tr_o,
        'w3_orig_ntr': w3_ntr_o,
        'w3_orig_co': w3_co_o,
        'w3_orig_nco': w3_nco_o,
        'w6_orig_all': w6_all_o,
        'w6_orig_pay': w6_pay_o,
        'w6_orig_npay': w6_npay_o,
        'w6_orig_m15': w6_m15_o,
        'w6_orig_tr': w6_tr_o,
        'w6_orig_ntr': w6_ntr_o,
        'w6_orig_co': w6_co_o,
        'w12_orig_all': w12_all_o,
        'w12_orig_tr': w12_tr_o,
        'w12_orig_ntr': w12_ntr_o,
        'w24_orig_tr': w24_tr_o,
        'w24_orig_ntr': w24_ntr_o,

        # Testing Burst contrast features
        'pay_w4_min_amt': pay_w4_min,
        'pay_w4_max_amt': pay_w4_max,
        'pay_w4_max_min_ratio': np.where(pay_w4_min > 0, pay_w4_max / (pay_w4_min + 0.01), -1.0).astype(np.float32),
        'pay_w4_min_to_clean_med': np.where(pay_w4_min > 0, pay_w4_min / (clean_med + eps), -1.0).astype(np.float32),
        'pay_w6_m15_share': (w6_m15_o / np.maximum(w6_pay_o, 1.0)).astype(np.float32),

        # Structuring vs Payroll contrast features
        'tr_w12_max_step_cnt': tr_w12_max_step_cnt,
        'tr_w12_active_steps': tr_w12_active_steps,
        'tr_cadence_w1_over_w12': (w1_tr_o / np.maximum(w12_tr_o, 1.0)).astype(np.float32),
        'tr_cadence_step_density': (w12_tr_o / np.maximum(tr_w12_active_steps, 1.0)).astype(np.float32),
        'w12_ntr_mean_amt': w12_ntr_mean.astype(np.float32),
        'w12_ntr_cv': w12_ntr_cv,
        'w24_ntr_cv': w24_ntr_cv,
        'amt_to_w12_ntr_mean': np.where(w12_ntr_o >= 2, amts / (w12_ntr_mean + eps), -1.0).astype(np.float32),

        # Causal backward & forward velocity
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

        # --- Pillar 6 & 7: 1-to-1 Pass-Through, Split Flow & Layering Ring Propagation ---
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

        # Split/Aggregate Many-to-Many Flow Conservation
        'orig_in_ntr_amt_w12': orig_in_ntr_amt_w12,
        'orig_in_ntr_cnt_w12': orig_in_ntr_cnt_w12,
        'orig_split_flow_ratio_w12': orig_split_flow_ratio_w12,
        'orig_bwd_in_to_amt_ratio': orig_bwd_in_to_amt_ratio,
        'dest_out_ntc_amt_w12': dest_out_ntc_amt_w12,
        'dest_out_ntc_cnt_w12': dest_out_ntc_cnt_w12,
        'dest_split_flow_ratio_w12': dest_split_flow_ratio_w12,
        'dest_fwd_out_to_amt_ratio': dest_fwd_out_to_amt_ratio,

        # Reused Mule Network Reputation & Multi-Hop Chain Propagation
        'orig_mule_pt_cnt': orig_mule_pt_cnt,
        'dest_mule_pt_cnt': dest_mule_pt_cnt,
        'orig_mule_pt_rate': (orig_mule_pt_cnt / np.maximum(p_df['orig_n_tr_in'].values, 1)).astype(np.float32),
        'dest_mule_pt_rate': (dest_mule_pt_cnt / np.maximum(p_df['dest_n_tr_in'].values, 1)).astype(np.float32),
        'orig_all_pt_cnt': orig_all_pt_cnt,
        'dest_all_pt_cnt': dest_all_pt_cnt,
        'chain_fwd_hops': chain_fwd_hops,
        'chain_bwd_hops': chain_bwd_hops,
        'chain_total_hops': (chain_fwd_hops + chain_bwd_hops).astype(np.int8),
        'chain_end_cashout': chain_end_cashout,
        'chain_max_mule': chain_max_mule,
        'chain_min_acct_tot': chain_min_acct_tot,

        # Episode-level Mule Spillover back to Sender (`nameOrig` in +-3h, +-6h, +-12h, +-24h)
        'w3_orig_mule_hits': w3_mhit_o,
        'w6_orig_mule_hits': w6_mhit_o,
        'w12_orig_mule_hits': w12_mhit_o,
        'w24_orig_mule_hits': w24_mhit_o,
        'w12_orig_mule_hit_share': (w12_mhit_o / np.maximum(w12_ntr_o, 1.0)).astype(np.float32),
        'w24_orig_mule_hit_share': (w24_mhit_o / np.maximum(w24_ntr_o, 1.0)).astype(np.float32),
    }

    feat_df = pd.DataFrame(feats)
    if verbose:
        print(f"  [Features] Assembled {feat_df.shape[1]} features for {feat_df.shape[0]} rows in {time.time() - t0:.1f}s total")
    return feat_df


if __name__ == '__main__':
    DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    test = pd.read_csv(f"{DATA_DIR}/test.csv")
    full = pd.concat([train[['step', 'type', 'amount', 'nameOrig', 'nameDest']],
                      test[['step', 'type', 'amount', 'nameOrig', 'nameDest']]], ignore_index=True)
    X_full = build_forensic_features(full, verbose=True)
    pl.from_pandas(X_full).write_parquet(f"{DATA_DIR}/features_v1.parquet")
    print("Saved data/features_v1.parquet successfully!")
