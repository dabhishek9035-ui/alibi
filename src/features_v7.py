import time
import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import linear_sum_assignment
from features_v4 import _count_episodes_and_loeo

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"


def _compute_exact_loo_q75(
    origs: np.ndarray, type_ids: np.ndarray, amts: np.ndarray,
    pspan: np.ndarray, fallback_med: np.ndarray, eps: float = 1e-5
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes exact Leave-One-Out 75th percentile amount per clean `(orig, type_id)`
    (`pspan > 24`) in O(N log N) via sorted NumPy slices.
    Prevents a single large historical clean transaction from clamping `amt_to_cot_max_loo`.
    """
    n = len(origs)
    ot_key = origs * 10 + type_ids.astype(np.int64)
    is_rep = pspan > 24
    rep_idx = np.flatnonzero(is_rep)

    if len(rep_idx) == 0:
        q75 = fallback_med.astype(np.float32)
        return q75, (amts / (q75 + eps)).astype(np.float32)

    rk = ot_key[rep_idx]
    ra = amts[rep_idx]
    ord_r = np.lexsort((ra, rk))
    sk = rk[ord_r]
    sa = ra[ord_r]

    uniq_k, starts, counts = np.unique(sk, return_index=True, return_counts=True)
    L_all = np.searchsorted(uniq_k, ot_key, side='left')
    found = (L_all < len(uniq_k)) & (uniq_k[np.minimum(L_all, len(uniq_k) - 1)] == ot_key)

    q75_out = np.full(n, -1.0, dtype=np.float64)
    q_idx = np.flatnonzero(found)
    for i in q_idx:
        g = L_all[i]
        st = starts[g]
        cnt = counts[g]
        if is_rep[i]:
            if cnt <= 1:
                continue
            rel = int(np.searchsorted(sa[st:st + cnt], amts[i], side='left'))
            cnt_loo = cnt - 1
            pos_q = int(0.75 * (cnt_loo - 1))
            actual_pos = pos_q if pos_q < rel else pos_q + 1
            q75_out[i] = sa[st + actual_pos]
        else:
            pos_q = int(0.75 * (cnt - 1))
            q75_out[i] = sa[st + pos_q]

    q75_final = np.where(q75_out > 0.0, q75_out, np.maximum(fallback_med, 1.0)).astype(np.float32)
    ratio_q75 = np.where(q75_out > 0.0, amts / (q75_out + eps), amts / (np.maximum(fallback_med, 1.0) + eps)).astype(np.float32)
    return q75_final, ratio_q75


def build_v7_features_and_links(
    full_df: pd.DataFrame, X5_df: pd.DataFrame, links4_df: pd.DataFrame, verbose: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Builds v7 zero-drift features & tight-fee graph links directly on top of `(full_df, X5_df, links4_df)`
    with zero target usage (safe for both full data and prefix-truncated censored slices).
    """
    t0 = time.time()
    n_all = len(full_df)
    steps = full_df['step'].values.astype(np.int64)
    types = full_df['type'].values
    amts = full_df['amount'].values.astype(np.float64)
    origs = full_df['nameOrig'].values.astype(np.int64)
    dests = full_df['nameDest'].values.astype(np.int64)

    # Sanitize boundary-drifting columns in-place on a copy of X5_df
    X7_base = X5_df.copy().reset_index(drop=True)
    X7_base['dist_sim_start'] = np.float32(72.0)
    X7_base['dist_sim_end'] = np.float32(72.0)
    for c in ['dt_next_orig', 'dt_prev_orig', 'dt_next_dest', 'dt_prev_dest']:
        X7_base[c] = np.minimum(X7_base[c].values, 72.0).astype(np.float32)
    for c in ['dt_next_pair', 'dt_prev_pair', 'dt_nearest_pair']:
        X7_base[c] = np.minimum(X7_base[c].values, 168.0).astype(np.float32)

    type_ids = X7_base['type_id'].values.astype(np.int8)
    pspan = X7_base['pair_undir_span'].values.astype(np.float64)
    pair_cnt = X7_base['pair_undir_cnt'].values.astype(np.float64)
    is_new_24h = X7_base['is_new_pair_24h'].values.astype(np.int8)

    # =========================================================================
    # 1. REUSED-MULE REPEAT CASH-AGENT DISAMBIGUATION (4 cols)
    # =========================================================================
    is_tr = (types == 'TRANSFER')
    is_co = (types == 'CASH_OUT')

    tr_in_rough = pd.DataFrame({
        'acct': dests[is_tr], 'in_step': steps[is_tr], 'in_amt': amts[is_tr]
    })
    co_out_rough = pd.DataFrame({
        'co_rid': np.flatnonzero(is_co), 'acct': origs[is_co], 'out_step': steps[is_co], 'out_amt': amts[is_co]
    })
    rc = tr_in_rough.merge(co_out_rough, on='acct', how='inner')
    dt_rc = rc['out_step'] - rc['in_step']
    rat_rc = rc['out_amt'] / np.maximum(rc['in_amt'], 1e-6)
    rc = rc[(dt_rc >= 0) & (dt_rc <= 24) & (rat_rc >= 0.895) & (rat_rc <= 1.005)]

    is_rough_linked_co = np.zeros(n_all, dtype=bool)
    if len(rc) > 0:
        is_rough_linked_co[rc['co_rid'].values] = True

    pair_u = np.minimum(origs, dests)
    pair_v = np.maximum(origs, dests)
    is_ci_deb = ((types == 'CASH_IN') | (types == 'DEBIT')).astype(np.int32)
    is_unlinked_clean = (
        (types == 'PAYMENT') | (types == 'DEBIT') | (types == 'CASH_IN') |
        (is_co & (~is_rough_linked_co))
    ).astype(np.int32)

    pair_df = pl.DataFrame({
        'pu': pair_u, 'pv': pair_v,
        'ci_deb': is_ci_deb, 'unl_clean': is_unlinked_clean,
    })
    pair_agg = pair_df.group_by(['pu', 'pv']).agg([
        pl.col('ci_deb').sum().alias('pair_ci_deb_cnt'),
        pl.col('unl_clean').sum().alias('pair_unlinked_clean_cnt'),
    ])
    pair_joined = pl.DataFrame({'pu': pair_u, 'pv': pair_v, 'rid': np.arange(n_all, dtype=np.int32)}).join(
        pair_agg, on=['pu', 'pv'], how='left'
    ).sort('rid')

    pair_ci_deb_cnt = pair_joined['pair_ci_deb_cnt'].fill_null(0).to_numpy().astype(np.float32)
    pair_unlinked_clean_cnt = pair_joined['pair_unlinked_clean_cnt'].fill_null(0).to_numpy().astype(np.float32)

    is_fraud_only_repeat_agent = (
        is_co & (pspan > 24.0) & (pair_cnt <= 4.0) &
        (pair_ci_deb_cnt == 0) & (pair_unlinked_clean_cnt == 0)
    ).astype(np.int8)
    is_eff_new_pair = ((is_new_24h == 1) | (is_fraud_only_repeat_agent == 1)).astype(np.int8)

    # =========================================================================
    # 2. TIGHT-FEE HUNGARIAN MATCHING (0.895..1.005, dt<=36, MAX_ACCEPT=0.35)
    # =========================================================================
    w12_ntr = X7_base['w12_orig_ntr'].values
    w12_cv = X7_base['w12_ntr_cv'].values
    is_struct_out = ((type_ids == 1) & (w12_ntr >= 3) & (w12_cv >= 0.0) & (w12_cv <= 0.25)).astype(np.int8)
    acm_all = X7_base['amt_to_clean_mod_med'].values.astype(np.float64)

    tr_in_df = pd.DataFrame({
        'in_rid': np.flatnonzero(is_tr),
        'in_step': steps[is_tr],
        'in_amt': amts[is_tr],
        'acct': dests[is_tr],
        'in_eff_new': is_eff_new_pair[is_tr],
        'in_acm': acm_all[is_tr],
    })
    tc_mask = is_tr | is_co
    tc_out_df = pd.DataFrame({
        'out_rid': np.flatnonzero(tc_mask),
        'out_step': steps[tc_mask],
        'out_amt': amts[tc_mask],
        'acct': origs[tc_mask],
        'out_eff_new': is_eff_new_pair[tc_mask],
        'out_struct': is_struct_out[tc_mask],
    })

    cand = tr_in_df.merge(tc_out_df, on='acct', how='inner')
    cand['dt'] = cand['out_step'] - cand['in_step']
    cand['ratio'] = cand['out_amt'] / np.maximum(cand['in_amt'], 1e-6)
    cand = cand[(cand['dt'] >= 0) & (cand['dt'] <= 36) & (cand['ratio'] >= 0.895) & (cand['ratio'] <= 1.005)].copy()

    cand['both_eff_new'] = (cand['in_eff_new'] & cand['out_eff_new']).astype(np.int8)
    cand['h_cost'] = (
        np.abs(cand['ratio'] - 0.952)
        + 0.003 * cand['dt']
        - 0.55 * cand['both_eff_new']
        - 0.15 * (cand['in_eff_new'] | cand['out_eff_new'])
        - 0.04 * np.clip(cand['in_acm'] - 1.5, 0.0, 4.0)
        + 0.40 * cand['out_struct']
    )

    in_per_out_tight = cand.groupby('out_rid')['in_rid'].nunique()
    out_per_in_tight = cand.groupby('in_rid')['out_rid'].nunique()

    MAX_ACCEPT_COST = 0.35
    BIG_M = 1e6
    h7_in_list, h7_out_list, h7_rat_list, h7_dt_list, h7_bn_list, h7_acct_list = [], [], [], [], [], []

    for acct_id, grp in cand.groupby('acct', sort=False):
        if len(grp) == 1:
            r0 = grp.iloc[0]
            if float(r0['h_cost']) < MAX_ACCEPT_COST:
                h7_in_list.append(int(r0['in_rid']))
                h7_out_list.append(int(r0['out_rid']))
                h7_rat_list.append(float(r0['ratio']))
                h7_dt_list.append(float(r0['dt']))
                h7_bn_list.append(int(r0['both_eff_new']))
                h7_acct_list.append(int(acct_id))
            continue

        u_ins = grp['in_rid'].unique()
        u_outs = grp['out_rid'].unique()
        ni, no = len(u_ins), len(u_outs)
        in_map = {v: i for i, v in enumerate(u_ins)}
        out_map = {v: j for j, v in enumerate(u_outs)}

        cost_mat = np.full((ni, no + ni), BIG_M, dtype=np.float64)
        for i in range(ni):
            cost_mat[i, no + i] = MAX_ACCEPT_COST

        info_lookup = {}
        for ir, orid, hc, rat, dtv, bnv in zip(
            grp['in_rid'].values, grp['out_rid'].values, grp['h_cost'].values,
            grp['ratio'].values, grp['dt'].values, grp['both_eff_new'].values
        ):
            ii, jj = in_map[ir], out_map[orid]
            if hc < cost_mat[ii, jj]:
                cost_mat[ii, jj] = hc
                info_lookup[(ii, jj)] = (int(ir), int(orid), float(rat), float(dtv), int(bnv))

        row_ind, col_ind = linear_sum_assignment(cost_mat)
        for ii, jj in zip(row_ind, col_ind):
            if jj < no and (ii, jj) in info_lookup and cost_mat[ii, jj] < MAX_ACCEPT_COST:
                ir, orid, rat, dtv, bnv = info_lookup[(ii, jj)]
                h7_in_list.append(ir)
                h7_out_list.append(orid)
                h7_rat_list.append(rat)
                h7_dt_list.append(dtv)
                h7_bn_list.append(bnv)
                h7_acct_list.append(int(acct_id))

    h7_in_arr = np.array(h7_in_list, dtype=np.int32)
    h7_out_arr = np.array(h7_out_list, dtype=np.int32)
    h7_rat_arr = np.array(h7_rat_list, dtype=np.float32)
    h7_dt_arr = np.array(h7_dt_list, dtype=np.float32)
    h7_bn_arr = np.array(h7_bn_list, dtype=np.int8)
    h7_acct_arr = np.array(h7_acct_list, dtype=np.int64)

    hung7_next_tx = np.full(n_all, -1, dtype=np.int32)
    hung7_prev_tx = np.full(n_all, -1, dtype=np.int32)
    hung7_fwd_ratio = np.full(n_all, -1.0, dtype=np.float32)
    hung7_fwd_dt = np.full(n_all, -1.0, dtype=np.float32)
    hung7_fwd_eff_bn = np.zeros(n_all, dtype=np.int8)
    hung7_bwd_ratio = np.full(n_all, -1.0, dtype=np.float32)
    hung7_bwd_dt = np.full(n_all, -1.0, dtype=np.float32)
    hung7_bwd_eff_bn = np.zeros(n_all, dtype=np.int8)

    if len(h7_in_arr) > 0:
        hung7_next_tx[h7_in_arr] = h7_out_arr
        hung7_prev_tx[h7_out_arr] = h7_in_arr
        hung7_fwd_ratio[h7_in_arr] = h7_rat_arr
        hung7_fwd_dt[h7_in_arr] = h7_dt_arr
        hung7_fwd_eff_bn[h7_in_arr] = h7_bn_arr
        hung7_bwd_ratio[h7_out_arr] = h7_rat_arr
        hung7_bwd_dt[h7_out_arr] = h7_dt_arr
        hung7_bwd_eff_bn[h7_out_arr] = h7_bn_arr

    hung7_comp_in_tight = np.zeros(n_all, dtype=np.float32)
    vhn7 = hung7_next_tx >= 0
    if np.any(vhn7):
        hung7_comp_in_tight[vhn7] = np.maximum(
            pd.Series(hung7_next_tx[vhn7]).map(in_per_out_tight).fillna(1).values - 1.0, 0.0
        ).astype(np.float32)

    hung7_comp_out_tight = np.zeros(n_all, dtype=np.float32)
    vhp7 = hung7_prev_tx >= 0
    if np.any(vhp7):
        hung7_comp_out_tight[vhp7] = np.maximum(
            pd.Series(hung7_prev_tx[vhp7]).map(out_per_in_tight).fillna(1).values - 1.0, 0.0
        ).astype(np.float32)

    # =========================================================================
    # 3. 1-TO-2 SPLIT & 2-TO-1 MERGE PARTNER LINKS
    # =========================================================================
    split_p1 = np.full(n_all, -1, dtype=np.int32)
    split_p2 = np.full(n_all, -1, dtype=np.int32)
    merge_p1 = np.full(n_all, -1, dtype=np.int32)
    merge_p2 = np.full(n_all, -1, dtype=np.int32)

    sm_ins = pd.DataFrame({
        'in_rid': np.flatnonzero(is_tr & (is_eff_new_pair == 1)),
        'acct': dests[is_tr & (is_eff_new_pair == 1)],
        'in_step': steps[is_tr & (is_eff_new_pair == 1)],
        'in_amt': amts[is_tr & (is_eff_new_pair == 1)],
    })
    sm_outs = pd.DataFrame({
        'out_rid': np.flatnonzero(tc_mask & (is_eff_new_pair == 1)),
        'acct': origs[tc_mask & (is_eff_new_pair == 1)],
        'out_step': steps[tc_mask & (is_eff_new_pair == 1)],
        'out_amt': amts[tc_mask & (is_eff_new_pair == 1)],
    })
    sm_c = sm_ins.merge(sm_outs, on='acct', how='inner')
    sm_dt = sm_c['out_step'] - sm_c['in_step']
    sm_c = sm_c[(sm_dt >= 0) & (sm_dt <= 24) & (sm_c['out_amt'] < sm_c['in_amt'] * 1.005)].copy()

    if len(sm_c) > 0:
        a = sm_c[['in_rid', 'in_amt', 'out_rid', 'out_amt']]
        sp = a.merge(a, on=['in_rid', 'in_amt'], suffixes=('_1', '_2'))
        sp = sp[sp['out_rid_1'] < sp['out_rid_2']].copy()
        sp['rat'] = (sp['out_amt_1'] + sp['out_amt_2']) / np.maximum(sp['in_amt'], 1e-6)
        sp = sp[(sp['rat'] >= 0.895) & (sp['rat'] <= 1.005)].copy()
        if len(sp) > 0:
            sp['dev'] = np.abs(sp['rat'] - 0.952)
            sp = sp.sort_values('dev')
            sp_best = sp.drop_duplicates('in_rid')
            split_p1[sp_best['in_rid'].values] = sp_best['out_rid_1'].values.astype(np.int32)
            split_p2[sp_best['in_rid'].values] = sp_best['out_rid_2'].values.astype(np.int32)
            for _, row_s in sp_best.iterrows():
                ir, o1, o2 = int(row_s['in_rid']), int(row_s['out_rid_1']), int(row_s['out_rid_2'])
                if split_p1[o1] < 0:
                    split_p1[o1], split_p2[o1] = ir, o2
                if split_p1[o2] < 0:
                    split_p1[o2], split_p2[o2] = ir, o1

        b = sm_c[['out_rid', 'out_amt', 'in_rid', 'in_amt']]
        mg = b.merge(b, on=['out_rid', 'out_amt'], suffixes=('_1', '_2'))
        mg = mg[mg['in_rid_1'] < mg['in_rid_2']].copy()
        mg['rat'] = mg['out_amt'] / np.maximum(mg['in_amt_1'] + mg['in_amt_2'], 1e-6)
        mg = mg[(mg['rat'] >= 0.895) & (mg['rat'] <= 1.005)].copy()
        if len(mg) > 0:
            mg['dev'] = np.abs(mg['rat'] - 0.952)
            mg = mg.sort_values('dev')
            mg_best = mg.drop_duplicates('out_rid')
            merge_p1[mg_best['out_rid'].values] = mg_best['in_rid_1'].values.astype(np.int32)
            merge_p2[mg_best['out_rid'].values] = mg_best['in_rid_2'].values.astype(np.int32)
            for _, row_m in mg_best.iterrows():
                orid, i1, i2 = int(row_m['out_rid']), int(row_m['in_rid_1']), int(row_m['in_rid_2'])
                if merge_p1[i1] < 0:
                    merge_p1[i1], merge_p2[i1] = orid, i2
                if merge_p1[i2] < 0:
                    merge_p1[i2], merge_p2[i2] = orid, i1

    # =========================================================================
    # 4. HYBRID CITIZEN VS DEDICATED MULE STRUCTURAL PURITY (11 cols)
    # =========================================================================
    is_rep_pay = ((types == 'PAYMENT') & (pspan > 24.0)).astype(np.int32)
    is_clean_tx = ((types == 'CASH_IN') | (types == 'DEBIT') | (is_rep_pay == 1)).astype(np.int32)

    clean_acct_counts = pd.Series(is_clean_tx).groupby(origs).sum()
    orig_clean_tx_cnt = pd.Series(origs).map(clean_acct_counts).fillna(0.0).values.astype(np.float32)
    dest_clean_tx_cnt = pd.Series(dests).map(clean_acct_counts).fillna(0.0).values.astype(np.float32)

    bn7_mask = (h7_bn_arr == 1)
    if np.any(bn7_mask):
        pt7_mule_vc = pd.Series(h7_acct_arr[bn7_mask]).value_counts()
        orig_n_tight_pt = pd.Series(origs).map(pt7_mule_vc).fillna(0.0).values.astype(np.float32)
        dest_n_tight_pt = pd.Series(dests).map(pt7_mule_vc).fillna(0.0).values.astype(np.float32)
    else:
        orig_n_tight_pt = np.zeros(n_all, dtype=np.float32)
        dest_n_tight_pt = np.zeros(n_all, dtype=np.float32)

    orig_nt = np.maximum(X7_base['orig_n_total'].values.astype(np.float32), 1.0)
    dest_nt = np.maximum(X7_base['dest_n_total'].values.astype(np.float32), 1.0)

    orig_clean_channel_share = (orig_clean_tx_cnt / orig_nt).astype(np.float32)
    dest_clean_channel_share = (dest_clean_tx_cnt / dest_nt).astype(np.float32)
    orig_structural_mule_purity = (orig_n_tight_pt / orig_nt).astype(np.float32)
    dest_structural_mule_purity = (dest_n_tight_pt / dest_nt).astype(np.float32)

    is_tight_anom_pt = (h7_bn_arr == 1) & (X7_base['pt_out_is_structuring'].values[h7_in_arr] == 0)
    pm7_accts = h7_acct_arr[is_tight_anom_pt]
    pm7_steps = steps[h7_in_arr[is_tight_anom_pt]]
    _, _, orig_loeo_tight_mule_eps = _count_episodes_and_loeo(pm7_accts, pm7_steps, origs, steps, 30, 36)
    _, _, dest_loeo_tight_mule_eps = _count_episodes_and_loeo(pm7_accts, pm7_steps, dests, steps, 30, 36)

    orig_loeo_mule_purity = (orig_loeo_tight_mule_eps / np.log1p(orig_nt + 2.0)).astype(np.float32)
    dest_loeo_mule_purity = (dest_loeo_tight_mule_eps / np.log1p(dest_nt + 2.0)).astype(np.float32)

    is_linked7 = (hung7_next_tx >= 0) | (hung7_prev_tx >= 0)
    sender_idx = np.where(hung7_prev_tx >= 0, np.maximum(hung7_prev_tx, 0), np.arange(n_all, dtype=np.int32))
    mule_clean_share = np.where(is_tr, dest_clean_channel_share, orig_clean_channel_share)
    mule_nt = np.where(is_tr, dest_nt, orig_nt)
    sender_hdist0 = (X7_base['orig_min_dist_clean_h'].values[sender_idx] == 0).astype(np.float32)
    sender_otm = X7_base['amt_to_cot_max_loo'].values[sender_idx].astype(np.float32)
    hybrid_citizen_routine_pt_guard = np.where(
        is_linked7 & (is_tr | is_co),
        mule_clean_share * np.log1p(mule_nt) * sender_hdist0 * np.maximum(1.2 - sender_otm, 0.0),
        0.0
    ).astype(np.float32)

    # =========================================================================
    # 5. DEADZONE & LOO +-24H STRUCTURING BURST GUARDS (6 cols)
    # =========================================================================
    in_dz = X7_base['in_burst_deadzone_12_52'].values.astype(np.float32)
    o_hdist = X7_base['orig_min_dist_clean_h'].values.astype(np.float32)
    acm_f32 = acm_all.astype(np.float32)
    w6_m12 = X7_base['w6_orig_m12'].values.astype(np.float32)

    deadzone_victim_habit_guard = (
        ((in_dz == 1.0) & (o_hdist == 0.0)).astype(np.float32) * np.maximum(2.2 - acm_f32, 0.0)
    ).astype(np.float32)
    deadzone_offhour_hit_score = (
        (in_dz == 1.0).astype(np.float32) * np.log1p(np.maximum(w6_m12, 0.0)) * o_hdist * np.log1p(np.maximum(acm_f32 - 1.5, 0.0))
    ).astype(np.float32)

    # Exact Leave-One-Out +-24h Structuring Burst Amount Deviation (`float64` accumulators!)
    order_o = np.lexsort((steps, origs))
    inv_o = np.empty(n_all, dtype=np.int32)
    inv_o[order_o] = np.arange(n_all, dtype=np.int32)
    o_accts = origs[order_o]
    o_steps = steps[order_o]
    o_keys = o_accts * 10000 + o_steps

    is_eff_ntr = (is_tr & (is_eff_new_pair == 1)).astype(np.float64)
    lamts = np.log1p(amts)
    cnt_s = is_eff_ntr[order_o]
    amt_s = (is_eff_ntr * amts)[order_o]
    amt2_s = (is_eff_ntr * amts * amts)[order_o]
    lamt_s = (is_eff_ntr * lamts)[order_o]

    cs_cnt = np.concatenate(([0.0], np.cumsum(cnt_s)))
    cs_amt = np.concatenate(([0.0], np.cumsum(amt_s)))
    cs_amt2 = np.concatenate(([0.0], np.cumsum(amt2_s)))
    cs_lamt = np.concatenate(([0.0], np.cumsum(lamt_s)))

    L24 = np.searchsorted(o_keys, o_accts * 10000 + (o_steps - 24), side='left')
    R24 = np.searchsorted(o_keys, o_accts * 10000 + (o_steps + 24), side='right')

    tot_cnt_24 = (cs_cnt[R24] - cs_cnt[L24])[inv_o]
    tot_amt_24 = (cs_amt[R24] - cs_amt[L24])[inv_o]
    tot_amt2_24 = (cs_amt2[R24] - cs_amt2[L24])[inv_o]
    tot_lamt_24 = (cs_lamt[R24] - cs_lamt[L24])[inv_o]

    loo_cnt = np.maximum(tot_cnt_24 - is_eff_ntr, 0.0)
    loo_amt = np.maximum(tot_amt_24 - is_eff_ntr * amts, 0.0)
    loo_amt2 = np.maximum(tot_amt2_24 - is_eff_ntr * (amts ** 2), 0.0)
    loo_lamt = np.maximum(tot_lamt_24 - is_eff_ntr * lamts, 0.0)

    loo_mean = np.where(loo_cnt >= 1.0, loo_amt / np.maximum(loo_cnt, 1.0), 0.0)
    loo_lmean = np.where(loo_cnt >= 1.0, loo_lamt / np.maximum(loo_cnt, 1.0), 0.0)
    loo_var = np.where(loo_cnt >= 2.0, np.maximum(loo_amt2 / np.maximum(loo_cnt, 1.0) - loo_mean ** 2, 0.0), 0.0)

    loo_w24_ntr_cnt = loo_cnt.astype(np.float32)
    loo_w24_ntr_cv = np.where(loo_cnt >= 2.0, np.sqrt(loo_var) / (loo_mean + 1e-5), -1.0).astype(np.float32)
    amt_to_loo_w24_ntr_mean = np.where(loo_cnt >= 1.0, amts / (loo_mean + 1e-5), -1.0).astype(np.float32)
    abs_log_dev_loo_w24_ntr = np.where(loo_cnt >= 1.0, np.abs(lamts - loo_lmean), -1.0).astype(np.float32)

    # =========================================================================
    # 6. SOLO-ATO Q75 RATIO, OFF-HOUR SHOCKS & PARTNER BELIEFS (4 + 9 cols)
    # =========================================================================
    orig_clean_ot_q75_loo, amt_to_cot_q75_loo = _compute_exact_loo_q75(
        origs, type_ids, amts, pspan, X7_base['clean_mod_med'].values.astype(np.float64)
    )

    hdist_t = X7_base['type_min_dist_clean_h'].values.astype(np.float32)
    cash_conc = np.maximum(X7_base['orig_cash_agent_conc'].values.astype(np.float32), 0.0)
    amt_b72 = np.maximum(X7_base['amt_to_cust_in_b72'].values.astype(np.float32), 0.0)
    acm_pos = np.maximum(acm_f32, 0.0)

    solo_off_hour_med_shock = (
        is_eff_new_pair.astype(np.float32) * np.log1p(acm_pos) * (1.0 + 0.45 * hdist_t) * np.log1p(cash_conc + 0.5)
    ).astype(np.float32)
    solo_wallet_drain_shock = (
        is_eff_new_pair.astype(np.float32) * np.log1p(amt_b72) * np.log1p(acm_pos)
    ).astype(np.float32)

    hung7_in_tight_90_995 = (
        ((hung7_fwd_ratio >= 0.90) & (hung7_fwd_ratio <= 0.995)) |
        ((hung7_bwd_ratio >= 0.90) & (hung7_bwd_ratio <= 0.995))
    ).astype(np.int8)

    d_f = np.where(hung7_fwd_ratio > 0, np.abs(hung7_fwd_ratio - 0.952), 99.0)
    d_b = np.where(hung7_bwd_ratio > 0, np.abs(hung7_bwd_ratio - 0.952), 99.0)
    d_min = np.minimum(d_f, d_b)
    hung7_skim_dev_952 = np.where(d_min < 50.0, d_min, -1.0).astype(np.float32)

    ato_arr = X7_base['ato_solo_score'].values.astype(np.float32)
    hung7_up_acm = np.where(vhp7, acm_f32[np.maximum(hung7_prev_tx, 0)], -1.0).astype(np.float32)
    hung7_up_hdist = np.where(vhp7, hdist_t[np.maximum(hung7_prev_tx, 0)], -1.0).astype(np.float32)
    hung7_up_ato = np.where(vhp7, ato_arr[np.maximum(hung7_prev_tx, 0)], -1.0).astype(np.float32)

    sm_partners = np.column_stack([split_p1, split_p2, merge_p1, merge_p2])
    has_sm = np.any(sm_partners >= 0, axis=1)
    sm_acm = np.where(sm_partners >= 0, acm_f32[np.maximum(sm_partners, 0)], -1.0).max(axis=1)
    sm_ato = np.where(sm_partners >= 0, ato_arr[np.maximum(sm_partners, 0)], -1.0).max(axis=1)
    split_merge_partner_max_acm = np.where(has_sm, sm_acm, -1.0).astype(np.float32)
    split_merge_partner_max_ato = np.where(has_sm, sm_ato, -1.0).astype(np.float32)

    add_v7 = pd.DataFrame({
        # 4 repeat-agent disambiguation
        'pair_ci_deb_cnt': pair_ci_deb_cnt,
        'pair_unlinked_clean_cnt': pair_unlinked_clean_cnt,
        'is_fraud_only_repeat_agent': is_fraud_only_repeat_agent,
        'is_eff_new_pair': is_eff_new_pair,
        # 13 tight Hungarian matching + upstream partner shocks
        'hung7_fwd_ratio': hung7_fwd_ratio,
        'hung7_fwd_dt': hung7_fwd_dt,
        'hung7_fwd_eff_bn': hung7_fwd_eff_bn,
        'hung7_bwd_ratio': hung7_bwd_ratio,
        'hung7_bwd_dt': hung7_bwd_dt,
        'hung7_bwd_eff_bn': hung7_bwd_eff_bn,
        'hung7_in_tight_90_995': hung7_in_tight_90_995,
        'hung7_skim_dev_952': hung7_skim_dev_952,
        'hung7_comp_in_tight': hung7_comp_in_tight,
        'hung7_comp_out_tight': hung7_comp_out_tight,
        'hung7_up_acm': hung7_up_acm,
        'hung7_up_hdist': hung7_up_hdist,
        'hung7_up_ato': hung7_up_ato,
        # 2 split/merge partner shocks
        'split_merge_partner_max_acm': split_merge_partner_max_acm,
        'split_merge_partner_max_ato': split_merge_partner_max_ato,
        # 11 citizen vs mule structural purity
        'orig_clean_tx_cnt': orig_clean_tx_cnt,
        'dest_clean_tx_cnt': dest_clean_tx_cnt,
        'orig_clean_channel_share': orig_clean_channel_share,
        'dest_clean_channel_share': dest_clean_channel_share,
        'orig_structural_mule_purity': orig_structural_mule_purity,
        'dest_structural_mule_purity': dest_structural_mule_purity,
        'orig_loeo_tight_mule_eps': orig_loeo_tight_mule_eps,
        'dest_loeo_tight_mule_eps': dest_loeo_tight_mule_eps,
        'orig_loeo_mule_purity': orig_loeo_mule_purity,
        'dest_loeo_mule_purity': dest_loeo_mule_purity,
        'hybrid_citizen_routine_pt_guard': hybrid_citizen_routine_pt_guard,
        # 6 deadzone & LOO +-24h structuring burst guards
        'deadzone_victim_habit_guard': deadzone_victim_habit_guard,
        'deadzone_offhour_hit_score': deadzone_offhour_hit_score,
        'loo_w24_ntr_cnt': loo_w24_ntr_cnt,
        'loo_w24_ntr_cv': loo_w24_ntr_cv,
        'amt_to_loo_w24_ntr_mean': amt_to_loo_w24_ntr_mean,
        'abs_log_dev_loo_w24_ntr': abs_log_dev_loo_w24_ntr,
        # 4 LOO Q75 & solo shocks
        'orig_clean_ot_q75_loo': orig_clean_ot_q75_loo,
        'amt_to_cot_q75_loo': amt_to_cot_q75_loo,
        'solo_off_hour_med_shock': solo_off_hour_med_shock,
        'solo_wallet_drain_shock': solo_wallet_drain_shock,
    })

    assert add_v7.shape[1] == 40, f"Expected 40 v7 addon cols, got {add_v7.shape[1]}"
    n_nan = int(add_v7.isna().sum().sum())
    n_inf = int(np.isinf(add_v7.to_numpy(dtype=np.float64)).sum())
    assert n_nan == 0 and n_inf == 0, f"Invalid values in v7 addons: nan={n_nan}, inf={n_inf}"

    X7 = pd.concat([X7_base, add_v7], axis=1)

    links7 = links4_df.copy().reset_index(drop=True)
    links7['hung7_next_tx'] = hung7_next_tx
    links7['hung7_prev_tx'] = hung7_prev_tx
    links7['hung7_fwd_ratio'] = hung7_fwd_ratio
    links7['hung7_fwd_dt'] = hung7_fwd_dt
    links7['hung7_fwd_eff_bn'] = hung7_fwd_eff_bn
    links7['hung7_bwd_ratio'] = hung7_bwd_ratio
    links7['hung7_bwd_dt'] = hung7_bwd_dt
    links7['hung7_bwd_eff_bn'] = hung7_bwd_eff_bn
    links7['split_p1'] = split_p1
    links7['split_p2'] = split_p2
    links7['merge_p1'] = merge_p1
    links7['merge_p2'] = merge_p2

    if verbose:
        print(
            f"Built v7 features & links in {time.time() - t0:.1f}s: X7={X7.shape}, "
            f"hung7_edges={len(h7_in_arr)}, fraud_only_rep_agents={is_fraud_only_repeat_agent.sum()}, "
            f"splits={(split_p1 >= 0).sum()}, merges={(merge_p1 >= 0).sum()}",
            flush=True,
        )
    return X7, links7


def main():
    tr = pd.read_csv(f"{DATA_DIR}/train.csv")
    te = pd.read_csv(f"{DATA_DIR}/test.csv")
    cols = ['step', 'type', 'amount', 'nameOrig', 'nameDest']
    full_df = pd.concat([tr[cols], te[cols]], ignore_index=True)

    X5 = pl.read_parquet(f"{DATA_DIR}/features_v5_champ.parquet").to_pandas()
    links4 = pl.read_parquet(f"{DATA_DIR}/graph_links_v4.parquet").to_pandas()

    X7, links7 = build_v7_features_and_links(full_df, X5, links4, verbose=True)

    n_tr = len(tr)
    gid_mule = n_tr + 316277
    gid_cit = n_tr + 46937
    print(
        f"Check tid=316277 (gid={gid_mule}): is_fraud_only_repeat_agent={X7['is_fraud_only_repeat_agent'].iloc[gid_mule]}, "
        f"is_eff_new_pair={X7['is_eff_new_pair'].iloc[gid_mule]}, hung7_prev_tx={links7['hung7_prev_tx'].iloc[gid_mule]}, "
        f"hung7_bwd_eff_bn={links7['hung7_bwd_eff_bn'].iloc[gid_mule]}",
        flush=True,
    )
    print(
        f"Check tid=46937  (gid={gid_cit}): is_fraud_only_repeat_agent={X7['is_fraud_only_repeat_agent'].iloc[gid_cit]}, "
        f"is_eff_new_pair={X7['is_eff_new_pair'].iloc[gid_cit]}, hung7_prev_tx={links7['hung7_prev_tx'].iloc[gid_cit]}",
        flush=True,
    )
    assert X7['is_eff_new_pair'].iloc[gid_mule] == 1, "Expected tid=316277 to have is_eff_new_pair == 1!"
    assert links7['hung7_prev_tx'].iloc[gid_mule] == 764144, f"Expected hung7_prev_tx == 764144, got {links7['hung7_prev_tx'].iloc[gid_mule]}"
    assert X7['is_eff_new_pair'].iloc[gid_cit] == 0, "Expected citizen tid=46937 to have is_eff_new_pair == 0!"

    # Verify boundary sanitization
    assert float(X7['dist_sim_start'].min()) == 72.0 and float(X7['dist_sim_start'].max()) == 72.0
    assert float(X7['dist_sim_end'].min()) == 72.0 and float(X7['dist_sim_end'].max()) == 72.0
    assert float(X7['dt_next_orig'].max()) <= 72.0
    assert float(X7['dt_next_pair'].max()) <= 168.0

    pl.from_pandas(X7).write_parquet(f"{DATA_DIR}/features_v7.parquet")
    pl.from_pandas(links7).write_parquet(f"{DATA_DIR}/graph_links_v7.parquet")
    print("Saved data/features_v7.parquet and data/graph_links_v7.parquet!", flush=True)


if __name__ == '__main__':
    main()
