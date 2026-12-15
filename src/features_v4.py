import time
import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import linear_sum_assignment

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"


def _count_episodes_and_loeo(accts_ev: np.ndarray, steps_ev: np.ndarray,
                             q_accts: np.ndarray, q_steps: np.ndarray,
                             excl_half_win: int = 30, ep_gap: int = 36):
    """
    Given event occurrences `(accts_ev, steps_ev)`:
      1) Total count outside `[q_step - excl_half_win, q_step + excl_half_win]` (LOEO count)
      2) Total distinct episodes (gap > ep_gap) per account
      3) Distinct episodes strictly outside `[q_step - excl_half_win, q_step + excl_half_win]`!
    Runs in O(E log E + N log E) vectorized searchsorted!
    """
    n_q = len(q_accts)
    if len(accts_ev) == 0:
        z = np.zeros(n_q, dtype=np.float32)
        return z, z.copy(), z.copy()

    order = np.lexsort((steps_ev, accts_ev))
    a_s = accts_ev[order].astype(np.int64)
    t_s = steps_ev[order].astype(np.int64)
    keys_ev = a_s * 10000 + t_s

    # Total events per account & events inside [q - W, q + W]
    L_all = np.searchsorted(keys_ev, q_accts * 10000 - 1, side='right')
    R_all = np.searchsorted(keys_ev, q_accts * 10000 + 9999, side='right')
    tot_cnt = R_all - L_all

    L_in = np.searchsorted(keys_ev, q_accts * 10000 + (q_steps - excl_half_win), side='left')
    R_in = np.searchsorted(keys_ev, q_accts * 10000 + (q_steps + excl_half_win), side='right')
    loeo_cnt = np.maximum(tot_cnt - (R_in - L_in), 0).astype(np.float32)

    # Cluster events into distinct episodes per account (new episode whenever acct changes or dt > ep_gap)
    new_ep = np.ones(len(a_s), dtype=np.int32)
    if len(a_s) > 1:
        same_acct_close = (a_s[1:] == a_s[:-1]) & ((t_s[1:] - t_s[:-1]) <= ep_gap)
        new_ep[1:][same_acct_close] = 0

    # Keep one representative (start_step, end_step) per episode!
    ep_starts_idx = np.flatnonzero(new_ep == 1)
    ep_ends_idx = np.append(ep_starts_idx[1:] - 1, len(a_s) - 1)
    ep_acct = a_s[ep_starts_idx]
    ep_start_t = t_s[ep_starts_idx]
    ep_end_t = t_s[ep_ends_idx]

    keys_ep_start = ep_acct * 10000 + ep_start_t
    keys_ep_end = ep_acct * 10000 + ep_end_t

    Le_all = np.searchsorted(keys_ep_start, q_accts * 10000 - 1, side='right')
    Re_all = np.searchsorted(keys_ep_start, q_accts * 10000 + 9999, side='right')
    tot_eps = (Re_all - Le_all).astype(np.float32)

    # An episode overlaps [q_step - W, q_step + W] iff ep_start_t <= q_step + W AND ep_end_t >= q_step - W.
    # Since episodes of the same account are disjoint and ordered:
    # Episodes starting <= q_step + W on this account have index < idx_hi
    # Episodes ending < q_step - W on this account have index < idx_lo
    idx_hi = np.minimum(np.searchsorted(keys_ep_start, q_accts * 10000 + (q_steps + excl_half_win), side='right'), Re_all)
    idx_lo = np.maximum(np.searchsorted(keys_ep_end, q_accts * 10000 + (q_steps - excl_half_win), side='left'), Le_all)
    overlap_eps = np.maximum(idx_hi - idx_lo, 0)
    loeo_eps = np.maximum(tot_eps - overlap_eps, 0.0).astype(np.float32)

    return loeo_cnt, tot_eps, loeo_eps


def compute_v3_v4_addons(df_full: pd.DataFrame, X_v2: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Builds ALL v3 + v4 forensic features and upgraded Hungarian + Greedy graph links
    on top of `(df_full, X_v2)` with zero target usage (works identically on full data AND censored slices!).
    """
    t0 = time.time()
    n_all = len(df_full)
    eps = 1e-5

    steps = df_full['step'].values.astype(np.int64)
    origs = df_full['nameOrig'].values.astype(np.int64)
    dests = df_full['nameDest'].values.astype(np.int64)
    amts = df_full['amount'].values.astype(np.float64)
    log_amts = np.log1p(amts)
    hours = (steps % 24).astype(np.int8)

    type_ids = X_v2['type_id'].values.astype(np.int8)
    modality = X_v2['modality'].values.astype(np.int8)
    pspan = X_v2['pair_undir_span'].values
    is_new_pair = (pspan <= 24).astype(np.int32)
    is_rep_arr = (pspan > 24).astype(np.int32)
    is_clean = ((type_ids >= 3) | (pspan > 24)).astype(np.int32)

    # =========================================================================
    # 1. V3 CORE FEATURES (LOO Loyalty, Clean Per-Type Baselines & Hour P-Values)
    # =========================================================================
    df_tmp = pd.DataFrame({
        'orig': origs, 'type_id': type_ids, 'modality': modality, 'is_rep': is_rep_arr
    })
    ot_grp = df_tmp.groupby(['orig', 'type_id'])['is_rep'].agg(['count', 'sum'])
    om_grp = df_tmp.groupby(['orig', 'modality'])['is_rep'].agg(['count', 'sum'])

    ot_idx = pd.MultiIndex.from_arrays([origs, type_ids])
    om_idx = pd.MultiIndex.from_arrays([origs, modality])

    ot_cnt = ot_grp['count'].reindex(ot_idx).values
    ot_rep_sum = ot_grp['sum'].reindex(ot_idx).values
    ot_cnt_loo = np.maximum(ot_cnt - 1, 0)
    orig_type_loyalty_loo = np.where(
        ot_cnt_loo > 0, (ot_rep_sum - is_rep_arr) / np.maximum(ot_cnt_loo, 1), -1.0
    ).astype(np.float32)

    om_cnt = om_grp['count'].reindex(om_idx).values
    om_rep_sum = om_grp['sum'].reindex(om_idx).values
    om_cnt_loo = np.maximum(om_cnt - 1, 0)
    orig_mod_loyalty_loo = np.where(
        om_cnt_loo > 0, (om_rep_sum - is_rep_arr) / np.maximum(om_cnt_loo, 1), -1.0
    ).astype(np.float32)

    # Clean-only per-(nameOrig, type_id) LOO Median, Max, AND Log-Amount Mean/Std!
    pl_clean_ot = pl.DataFrame({
        'orig': origs[pspan > 24],
        'type_id': type_ids[pspan > 24],
        'amount': amts[pspan > 24],
        'log_amt': log_amts[pspan > 24],
    }).group_by(['orig', 'type_id']).agg([
        pl.len().alias('cot_n'),
        pl.col('amount').median().alias('cot_med'),
        pl.col('amount').top_k(2).alias('cot_top2'),
        pl.col('log_amt').sum().alias('cot_lsum'),
        (pl.col('log_amt') ** 2).sum().alias('cot_lsum2'),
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
    cot_lsum = pl_join_cot['cot_lsum'].fill_null(0.0).to_numpy()
    cot_lsum2 = pl_join_cot['cot_lsum2'].fill_null(0.0).to_numpy()

    cot_n_loo = np.maximum(cot_n - is_rep_arr, 0).astype(np.float32)
    cot_max_loo = np.where((is_rep_arr == 1) & (np.abs(amts - cot_m1) < 1e-6), cot_m2, cot_m1)
    amt_to_cot_med = np.where(cot_med > 0, amts / (cot_med + eps), X_v2['amt_to_orig_type_med'].values).astype(np.float32)
    amt_to_cot_max_loo = np.where(cot_max_loo > 0, amts / (cot_max_loo + eps), X_v2['amt_to_ot_loo_max'].values).astype(np.float32)

    # Smooth Bayesian-shrunk LOO Log-Amount Z-score per (nameOrig, type_id)!
    lsum_loo = cot_lsum - is_rep_arr * log_amts
    lsum2_loo = cot_lsum2 - is_rep_arr * (log_amts ** 2)
    fallback_lmean = np.log1p(np.maximum(X_v2['clean_mod_med'].values, 1.0))
    cot_lmean_loo = np.where(cot_n_loo > 0, lsum_loo / np.maximum(cot_n_loo, 1.0), fallback_lmean)
    cot_lvar_emp = np.where(
        cot_n_loo >= 2,
        np.maximum((lsum2_loo - (lsum_loo ** 2) / np.maximum(cot_n_loo, 1.0)) / np.maximum(cot_n_loo - 1.0, 1.0), 0.01),
        0.35 ** 2
    )
    # Shrink empirical variance toward prior variance (0.35^2) with prior weight k=3 so small n never explodes!
    cot_lstd_shrunk = np.sqrt((cot_n_loo * cot_lvar_emp + 3.0 * (0.35 ** 2)) / (cot_n_loo + 3.0))
    log_amt_z_cot_loo = ((log_amts - cot_lmean_loo) / np.maximum(cot_lstd_shrunk, 0.15)).astype(np.float32)

    # Type-Specific Clean Hour Support Distance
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

    # =========================================================================
    # 2. V4 EXTENDED VELOCITY WINDOWS & CASH-AGENT CONCENTRATION
    # =========================================================================
    order_o = np.lexsort((steps, origs))
    inv_o = np.empty(n_all, dtype=np.int32)
    inv_o[order_o] = np.arange(n_all, dtype=np.int32)
    o_accts, o_steps = origs[order_o], steps[order_o]
    o_keys = o_accts * 10000 + o_steps

    nco_s = ((type_ids == 2) & (is_new_pair == 1)).astype(np.float64)[order_o]
    npay_s = ((type_ids == 0) & (is_new_pair == 1)).astype(np.float64)[order_o]
    ncand_s = ((type_ids <= 2) & (is_new_pair == 1)).astype(np.float64)[order_o]
    nco_amt_s = nco_s * amts[order_o]

    def _wsum_1d(vals_sorted, wl, wr):
        cs = np.concatenate(([0.0], np.cumsum(vals_sorted)))
        L = np.searchsorted(o_keys, o_accts * 10000 + (o_steps - wl), side='left')
        R = np.searchsorted(o_keys, o_accts * 10000 + (o_steps + wr), side='right')
        return (cs[R] - cs[L])[inv_o].astype(np.float32)

    w12_orig_nco = _wsum_1d(nco_s, 12, 12)
    w24_orig_nco = _wsum_1d(nco_s, 24, 24)
    w48_orig_nco = _wsum_1d(nco_s, 48, 48)
    w24_orig_nco_amt = _wsum_1d(nco_amt_s, 24, 24)
    w12_orig_npay = _wsum_1d(npay_s, 12, 12)
    w24_orig_npay = _wsum_1d(npay_s, 24, 24)
    w24_orig_ncand = _wsum_1d(ncand_s, 24, 24)

    # Clean Cash-Agent Concentration (`CASH_OUT + CASH_IN` with `pair_undir_span > 24` or `type == CASH_IN`)
    is_clean_cash = ((modality == 2) & ((type_ids == 3) | (pspan > 24)))
    cash_df = pd.DataFrame({
        'orig': origs[is_clean_cash],
        'dest': dests[is_clean_cash]
    })
    cash_grp = cash_df.groupby('orig')['dest'].agg(['count', 'nunique'])
    orig_clean_cash_cnt_raw = pd.Series(origs).map(cash_grp['count']).fillna(0).values
    orig_clean_cash_agents = pd.Series(origs).map(cash_grp['nunique']).fillna(0).values.astype(np.float32)
    orig_clean_cash_tx_loo = np.maximum(orig_clean_cash_cnt_raw - is_clean_cash.astype(np.int32), 0).astype(np.float32)
    orig_cash_agent_conc = (orig_clean_cash_tx_loo / (orig_clean_cash_agents + 0.5)).astype(np.float32)

    # Testing Burst Deadzone & Victim Normality Features (fixes FP 90176!)
    w6_m12 = X_v2['w6_orig_m12'].values
    in_burst_deadzone_12_52 = ((type_ids == 0) & (w6_m12 >= 2) & (amts > 12.02) & (amts < 52.0)).astype(np.int8)
    pay_dist_from_deadzone = np.where(
        type_ids == 0,
        np.maximum(12.02 - amts, amts - 52.0),
        0.0
    ).astype(np.float32)

    # =========================================================================
    # 3. V4 HUNGARIAN MIN-COST BIPARTITE PASS-THROUGH MATCHING + COLLISIONS
    # =========================================================================
    w12_ntr_all = X_v2['w12_orig_ntr'].values
    w12_cv_all = X_v2['w12_ntr_cv'].values
    is_struct_out_all = ((type_ids == 1) & (w12_ntr_all >= 3) & (w12_cv_all >= 0.0) & (w12_cv_all <= 0.25)).astype(np.int8)

    work_pd = pd.DataFrame({
        'row_id': np.arange(n_all, dtype=np.int32),
        'step': steps,
        'type_id': type_ids,
        'amount': amts,
        'nameOrig': origs,
        'nameDest': dests,
        'pspan': pspan,
        'is_struct': is_struct_out_all,
        'amt_cm': X_v2['amt_to_clean_mod_med'].values,
    })

    tr_in = work_pd[work_pd['type_id'] == 1][
        ['row_id', 'step', 'amount', 'nameDest', 'pspan', 'amt_cm']
    ].rename(columns={'row_id': 'in_rid', 'step': 'in_step', 'amount': 'in_amt', 'nameDest': 'acct', 'pspan': 'in_pspan', 'amt_cm': 'in_acm'})

    tc_out = work_pd[work_pd['type_id'].isin([1, 2])][
        ['row_id', 'step', 'type_id', 'amount', 'nameOrig', 'pspan', 'is_struct']
    ].rename(columns={'row_id': 'out_rid', 'step': 'out_step', 'type_id': 'out_type', 'amount': 'out_amt', 'nameOrig': 'acct', 'pspan': 'out_pspan', 'is_struct': 'out_struct'})

    cand = tr_in.merge(tc_out, on='acct', how='inner')
    cand['dt'] = cand['out_step'] - cand['in_step']
    cand = cand[(cand['dt'] >= 0) & (cand['dt'] <= 48)].copy()
    cand['ratio'] = cand['out_amt'] / cand['in_amt']
    cand = cand[(cand['ratio'] >= 0.82) & (cand['ratio'] <= 1.006)].copy()

    cand['in_new'] = (cand['in_pspan'] <= 24).astype(np.int8)
    cand['out_new'] = (cand['out_pspan'] <= 24).astype(np.int8)
    cand['both_new'] = (cand['in_new'] & cand['out_new']).astype(np.int8)

    # Hungarian cost: favors ~0.948 fee ratio, short dt, new-pair edges, anomalous sender, and penalizes matching into a structuring smurf burst!
    cand['h_cost'] = (
        np.abs(cand['ratio'] - 0.948)
        + 0.0025 * cand['dt']
        - 0.55 * cand['both_new']
        - 0.15 * (cand['in_new'] | cand['out_new'])
        - 0.04 * np.clip(cand['in_acm'] - 1.5, 0.0, 4.0)
        + 0.35 * cand['out_struct']
    )

    # Count candidate collisions on strict range [0.85, 1.005]
    strict_c = cand[(cand['ratio'] >= 0.85) & (cand['ratio'] <= 1.005)]
    in_per_out_vc = strict_c.groupby('out_rid')['in_rid'].nunique()
    out_per_in_vc = strict_c.groupby('in_rid')['out_rid'].nunique()

    # Exact Greedy 1-to-1 (matching v2 baseline link indices)
    cand['v2_err'] = np.abs(cand['ratio'] - 0.955) + 0.002 * cand['dt'] - 0.5 * cand['both_new'] - 0.2 * (cand['in_new'] | cand['out_new'])
    g_cand = strict_c.assign(v2_err=cand.loc[strict_c.index, 'v2_err']).sort_values('v2_err')
    used_i_g, used_o_g = set(), set()
    g_in, g_out = [], []
    for ir, orid in zip(g_cand['in_rid'].values, g_cand['out_rid'].values):
        if ir not in used_i_g and orid not in used_o_g:
            used_i_g.add(ir)
            used_o_g.add(orid)
            g_in.append(ir)
            g_out.append(orid)
    next_tx_g = np.full(n_all, -1, dtype=np.int32)
    prev_tx_g = np.full(n_all, -1, dtype=np.int32)
    next_tx_g[np.array(g_in, dtype=np.int32)] = np.array(g_out, dtype=np.int32)
    prev_tx_g[np.array(g_out, dtype=np.int32)] = np.array(g_in, dtype=np.int32)

    # Solve Exact Per-Account Hungarian Assignment (`linear_sum_assignment`) on strict_c!
    h_in_list, h_out_list, h_rat_list, h_dt_list, h_bn_list, h_acct_list = [], [], [], [], [], []
    BIG_M = 1e6
    MAX_ACCEPT_COST = 0.50  # generous upper bound since valid edges have h_cost <= ~0.25

    for acct_id, grp in strict_c.groupby('acct', sort=False):
        if len(grp) == 1:
            r0 = grp.iloc[0]
            h_in_list.append(int(r0['in_rid']))
            h_out_list.append(int(r0['out_rid']))
            h_rat_list.append(float(r0['ratio']))
            h_dt_list.append(float(r0['dt']))
            h_bn_list.append(int(r0['both_new']))
            h_acct_list.append(int(acct_id))
            continue

        u_ins = grp['in_rid'].unique()
        u_outs = grp['out_rid'].unique()
        ni, no = len(u_ins), len(u_outs)
        in_map = {v: i for i, v in enumerate(u_ins)}
        out_map = {v: j for j, v in enumerate(u_outs)}

        # Rectangular cost matrix with dummy slack columns of cost MAX_ACCEPT_COST so bad edges can stay unmatched!
        cost_mat = np.full((ni, no + ni), BIG_M, dtype=np.float64)
        for i in range(ni):
            cost_mat[i, no + i] = MAX_ACCEPT_COST

        info_lookup = {}
        for ir, orid, hc, rat, dtv, bnv in zip(
            grp['in_rid'].values, grp['out_rid'].values, grp['h_cost'].values,
            grp['ratio'].values, grp['dt'].values, grp['both_new'].values
        ):
            ii, jj = in_map[ir], out_map[orid]
            if hc < cost_mat[ii, jj]:
                cost_mat[ii, jj] = hc
                info_lookup[(ii, jj)] = (int(ir), int(orid), float(rat), float(dtv), int(bnv))

        row_ind, col_ind = linear_sum_assignment(cost_mat)
        for ii, jj in zip(row_ind, col_ind):
            if jj < no and (ii, jj) in info_lookup:
                ir, orid, rat, dtv, bnv = info_lookup[(ii, jj)]
                h_in_list.append(ir)
                h_out_list.append(orid)
                h_rat_list.append(rat)
                h_dt_list.append(dtv)
                h_bn_list.append(bnv)
                h_acct_list.append(int(acct_id))

    h_in_arr = np.array(h_in_list, dtype=np.int32)
    h_out_arr = np.array(h_out_list, dtype=np.int32)
    h_rat_arr = np.array(h_rat_list, dtype=np.float32)
    h_dt_arr = np.array(h_dt_list, dtype=np.float32)
    h_bn_arr = np.array(h_bn_list, dtype=np.int8)
    h_acct_arr = np.array(h_acct_list, dtype=np.int64)

    hung_next_tx = np.full(n_all, -1, dtype=np.int32)
    hung_prev_tx = np.full(n_all, -1, dtype=np.int32)
    hung_fwd_ratio = np.full(n_all, -1.0, dtype=np.float32)
    hung_fwd_dt = np.full(n_all, -1.0, dtype=np.float32)
    hung_fwd_bn = np.zeros(n_all, dtype=np.int8)
    hung_bwd_ratio = np.full(n_all, -1.0, dtype=np.float32)
    hung_bwd_dt = np.full(n_all, -1.0, dtype=np.float32)
    hung_bwd_bn = np.zeros(n_all, dtype=np.int8)

    hung_next_tx[h_in_arr] = h_out_arr
    hung_prev_tx[h_out_arr] = h_in_arr
    hung_fwd_ratio[h_in_arr] = h_rat_arr
    hung_fwd_dt[h_in_arr] = h_dt_arr
    hung_fwd_bn[h_in_arr] = h_bn_arr
    hung_bwd_ratio[h_out_arr] = h_rat_arr
    hung_bwd_dt[h_out_arr] = h_dt_arr
    hung_bwd_bn[h_out_arr] = h_bn_arr

    # Collision & Structuring Disambiguation Features!
    pt_competing_in_cnt = np.zeros(n_all, dtype=np.float32)
    valid_hn = hung_next_tx >= 0
    matched_outs_for_in = hung_next_tx[valid_hn]
    pt_competing_in_cnt[valid_hn] = np.maximum(
        pd.Series(matched_outs_for_in).map(in_per_out_vc).fillna(1).values - 1.0, 0.0
    ).astype(np.float32)

    pt_competing_out_cnt = np.zeros(n_all, dtype=np.float32)
    valid_hp = hung_prev_tx >= 0
    matched_ins_for_out = hung_prev_tx[valid_hp]
    pt_competing_out_cnt[valid_hp] = np.maximum(
        pd.Series(matched_ins_for_out).map(out_per_in_vc).fillna(1).values - 1.0, 0.0
    ).astype(np.float32)

    pt_out_is_structuring = np.zeros(n_all, dtype=np.int8)
    pt_out_is_structuring[valid_hn] = is_struct_out_all[matched_outs_for_in]

    hung_disagrees_greedy = (
        ((hung_next_tx != next_tx_g) & ((hung_next_tx >= 0) | (next_tx_g >= 0))) |
        ((hung_prev_tx != prev_tx_g) & ((hung_prev_tx >= 0) | (prev_tx_g >= 0)))
    ).astype(np.int8)

    pt_fwd_skim_dev = np.where(hung_fwd_ratio > 0, np.abs(hung_fwd_ratio - 0.946), -1.0).astype(np.float32)
    pt_bwd_skim_dev = np.where(hung_bwd_ratio > 0, np.abs(hung_bwd_ratio - 0.946), -1.0).astype(np.float32)

    # =========================================================================
    # 4. V3 WINDOWED PT + V4 LOEO EPISODE-CLUSTERED MULE COUNTS (ZERO SELF-BIAS!)
    # =========================================================================
    m1_in_bn = (hung_fwd_bn == 1).astype(np.float64)
    m1_out_bn = (hung_bwd_bn == 1).astype(np.float64)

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

    cs_oout = np.concatenate(([0.0], np.cumsum(m1_out_bn[order_o])))
    L_o24 = np.searchsorted(o_keys, o_accts * 10000 + (o_steps - 24), side='left')
    R_o24 = np.searchsorted(o_keys, o_accts * 10000 + (o_steps + 24), side='right')
    L_o48 = np.searchsorted(o_keys, o_accts * 10000 + (o_steps - 48), side='left')
    R_o48 = np.searchsorted(o_keys, o_accts * 10000 + (o_steps + 48), side='right')
    orig_w24_pt_cnt = (cs_oout[R_o24] - cs_oout[L_o24])[inv_o].astype(np.float32)
    orig_w48_pt_cnt = (cs_oout[R_o48] - cs_oout[L_o48])[inv_o].astype(np.float32)

    # LOEO (`excluding +-30h`) Pass-Through & Pure-Mule Episode Counts!
    bn_mask = h_bn_arr == 1
    bn_accts = h_acct_arr[bn_mask]
    bn_steps = steps[h_in_arr[bn_mask]]

    orig_loeo_pt_cnt, orig_tot_pt_eps, orig_loeo_pt_eps = _count_episodes_and_loeo(bn_accts, bn_steps, origs, steps, 30, 36)
    dest_loeo_pt_cnt, dest_tot_pt_eps, dest_loeo_pt_eps = _count_episodes_and_loeo(bn_accts, bn_steps, dests, steps, 30, 36)

    # High-purity anomaly-verified pass-through events (`is_anom_pt_h`)
    ir_h, or_h = h_in_arr, h_out_arr
    is_anom_pt_h = (h_bn_arr == 1) & (pt_out_is_structuring[ir_h] == 0) & (
        (X_v2['amt_to_clean_mod_med'].values[ir_h] > 2.2) |
        (X_v2['orig_min_dist_clean_h'].values[ir_h] >= 1.0) |
        (X_v2['w12_orig_ntr'].values[ir_h] >= 2) |
        (X_v2['w6_orig_m12'].values[ir_h] >= 2) |
        (X_v2['orig_n_total'].values[ir_h] <= 6) |
        (X_v2['dest_n_total'].values[or_h] <= 6) |
        (hung_next_tx[or_h] >= 0) |
        (hung_prev_tx[ir_h] >= 0)
    )
    pm_accts = h_acct_arr[is_anom_pt_h]
    pm_steps = steps[ir_h[is_anom_pt_h]]

    orig_loeo_pure_mule_cnt, orig_tot_mule_eps, orig_loeo_mule_eps = _count_episodes_and_loeo(pm_accts, pm_steps, origs, steps, 30, 36)
    dest_loeo_pure_mule_cnt, dest_tot_mule_eps, dest_loeo_mule_eps = _count_episodes_and_loeo(pm_accts, pm_steps, dests, steps, 30, 36)

    # Propagate LOEO mule episodes across Hungarian multi-hop chain!
    chain_loeo_max_mule_eps = np.maximum(orig_loeo_mule_eps, dest_loeo_mule_eps).copy()
    cur_f = hung_next_tx.copy()
    for _ in range(5):
        v = cur_f >= 0
        if not np.any(v):
            break
        vt = cur_f[v]
        chain_loeo_max_mule_eps[v] = np.maximum(chain_loeo_max_mule_eps[v], np.maximum(orig_loeo_mule_eps[vt], dest_loeo_mule_eps[vt]))
        cur_f[v] = hung_next_tx[vt]

    cur_b = hung_prev_tx.copy()
    for _ in range(5):
        v = cur_b >= 0
        if not np.any(v):
            break
        vs = cur_b[v]
        chain_loeo_max_mule_eps[v] = np.maximum(chain_loeo_max_mule_eps[v], np.maximum(orig_loeo_mule_eps[vs], dest_loeo_mule_eps[vs]))
        cur_b[v] = hung_prev_tx[vs]

    # Explicit 1-hop victim-sender -> clean-non-mule-dest indicator (catches FP 596722!)
    is_1hop_clean_dest_past_victim = (
        (type_ids == 1) & (hung_fwd_bn == 1) & (hung_prev_tx < 0) &
        (hung_next_tx >= 0) & (dest_loeo_pure_mule_cnt == 0) & (orig_loeo_pure_mule_cnt >= 1)
    ).astype(np.int8)

    # Composite ATO & Solo-CashOut Continuous Scores
    ato_solo_score = (
        is_new_pair *
        np.log1p(np.maximum(X_v2['amt_to_ot_loo_max'].values, amt_to_cot_max_loo)) *
        (1.0 + np.maximum(orig_mod_loyalty_loo, 0.0)) *
        (1.0 + 0.35 * type_min_dist_clean_h + 0.15 * X_v2['orig_hour_circ_dist'].values)
    ).astype(np.float32)

    smooth_ato_logodds_proxy = (
        is_new_pair * (
            np.maximum(log_amt_z_cot_loo, -1.0)
            + 0.75 * np.maximum(orig_mod_loyalty_loo, 0.0) * np.log1p(orig_cash_agent_conc)
            + 0.25 * type_min_dist_clean_h
            + 0.12 * X_v2['orig_hour_circ_dist'].values
            + 0.60 * np.log1p(w24_orig_nco + X_v2['w12_orig_ntr'].values)
        )
    ).astype(np.float32)

    addons = pd.DataFrame({
        # v3 core (14)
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

        # v4 extended velocity, cash-agent & smooth Z-scores (14)
        'log_amt_z_cot_loo': log_amt_z_cot_loo,
        'w12_orig_nco': w12_orig_nco,
        'w24_orig_nco': w24_orig_nco,
        'w48_orig_nco': w48_orig_nco,
        'w24_orig_nco_amt': w24_orig_nco_amt,
        'w12_orig_npay': w12_orig_npay,
        'w24_orig_npay': w24_orig_npay,
        'w24_orig_ncand': w24_orig_ncand,
        'orig_clean_cash_agents': orig_clean_cash_agents,
        'orig_clean_cash_tx_loo': orig_clean_cash_tx_loo,
        'orig_cash_agent_conc': orig_cash_agent_conc,
        'in_burst_deadzone_12_52': in_burst_deadzone_12_52,
        'pay_dist_from_deadzone': pay_dist_from_deadzone,
        'smooth_ato_logodds_proxy': smooth_ato_logodds_proxy,

        # v4 Hungarian min-cost matching & collision/structuring disambiguation (11)
        'hung_fwd_ratio': hung_fwd_ratio,
        'hung_fwd_dt': hung_fwd_dt,
        'hung_fwd_bn': hung_fwd_bn,
        'hung_bwd_ratio': hung_bwd_ratio,
        'hung_bwd_dt': hung_bwd_dt,
        'hung_bwd_bn': hung_bwd_bn,
        'pt_competing_in_cnt': pt_competing_in_cnt,
        'pt_competing_out_cnt': pt_competing_out_cnt,
        'pt_out_is_structuring': pt_out_is_structuring,
        'hung_disagrees_greedy': hung_disagrees_greedy,
        'pt_fwd_skim_dev': pt_fwd_skim_dev,
        'pt_bwd_skim_dev': pt_bwd_skim_dev,

        # v4 LOEO episode-clustered mule counts (10)
        'orig_loeo_pt_cnt': orig_loeo_pt_cnt,
        'dest_loeo_pt_cnt': dest_loeo_pt_cnt,
        'orig_loeo_pt_eps': orig_loeo_pt_eps,
        'dest_loeo_pt_eps': dest_loeo_pt_eps,
        'orig_loeo_pure_mule_cnt': orig_loeo_pure_mule_cnt,
        'dest_loeo_pure_mule_cnt': dest_loeo_pure_mule_cnt,
        'orig_tot_mule_eps': orig_tot_mule_eps,
        'dest_tot_mule_eps': dest_tot_mule_eps,
        'orig_loeo_mule_eps': orig_loeo_mule_eps,
        'dest_loeo_mule_eps': dest_loeo_mule_eps,
        'chain_loeo_max_mule_eps': chain_loeo_max_mule_eps,
        'is_1hop_clean_dest_past_victim': is_1hop_clean_dest_past_victim,
    })

    X_v4_base = pd.concat([X_v2.reset_index(drop=True), addons], axis=1)

    # Best unrestricted links fallback
    best_fwd = cand.sort_values('h_cost').drop_duplicates('in_rid')
    best_bwd = cand.sort_values('h_cost').drop_duplicates('out_rid')
    bf_arr = np.full(n_all, -1, dtype=np.int32)
    bb_arr = np.full(n_all, -1, dtype=np.int32)
    bf_arr[best_fwd['in_rid'].values] = best_fwd['out_rid'].values.astype(np.int32)
    bb_arr[best_bwd['out_rid'].values] = best_bwd['in_rid'].values.astype(np.int32)

    links_v4 = pd.DataFrame({
        'next_tx': next_tx_g,
        'prev_tx': prev_tx_g,
        'hung_next_tx': hung_next_tx,
        'hung_prev_tx': hung_prev_tx,
        'link_fwd': np.where(hung_next_tx >= 0, hung_next_tx, bf_arr),
        'link_bwd': np.where(hung_prev_tx >= 0, hung_prev_tx, bb_arr),
    })

    if verbose:
        print(f"Built v4 base matrix: shape={X_v4_base.shape}, hung_matches={len(h_in_arr)}, disagreements={hung_disagrees_greedy.sum()} in {time.time() - t0:.1f}s!", flush=True)

    return X_v4_base, links_v4


def main():
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    test = pd.read_csv(f"{DATA_DIR}/test.csv")
    full = pd.concat([
        train[['step', 'type', 'amount', 'nameOrig', 'nameDest']],
        test[['step', 'type', 'amount', 'nameOrig', 'nameDest']]
    ], ignore_index=True)
    X_v2 = pl.read_parquet(f"{DATA_DIR}/features_v2.parquet").to_pandas()

    X_v4_base, links_v4 = compute_v3_v4_addons(full, X_v2, verbose=True)
    pl.from_pandas(X_v4_base).write_parquet(f"{DATA_DIR}/features_v4_base.parquet")
    pl.from_pandas(links_v4).write_parquet(f"{DATA_DIR}/graph_links_v4.parquet")
    print("Saved data/features_v4_base.parquet and data/graph_links_v4.parquet!", flush=True)


if __name__ == '__main__':
    main()
