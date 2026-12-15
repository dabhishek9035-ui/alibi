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

    # Boundaries per unique clean (orig, type_id)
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
            # Find position of self amount in sorted slice [st, st + cnt)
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


def build_v6_features_and_links(
    full_df: pd.DataFrame, X5_df: pd.DataFrame, links4_df: pd.DataFrame, verbose: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Builds v6 zero-drift features & tight-fee graph links on top of `(full_df, X5_df, links4_df)`
    with zero target usage (safe for both full data and prefix-truncated censored slices).
    """
    t0 = time.time()
    n_all = len(full_df)
    steps = full_df['step'].values.astype(np.int64)
    types = full_df['type'].values
    amts = full_df['amount'].values.astype(np.float64)
    origs = full_df['nameOrig'].values.astype(np.int64)
    dests = full_df['nameDest'].values.astype(np.int64)

    type_ids = X5_df['type_id'].values.astype(np.int8)
    pspan = X5_df['pair_undir_span'].values.astype(np.float64)
    pair_cnt = X5_df['pair_undir_cnt'].values.astype(np.float64)
    is_new_24h = X5_df['is_new_pair_24h'].values.astype(np.int8)

    # =========================================================================
    # 1. REUSED-MULE REPEAT CASH-AGENT DISAMBIGUATION (fixes tid=316277!)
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
    w12_ntr = X5_df['w12_orig_ntr'].values
    w12_cv = X5_df['w12_ntr_cv'].values
    is_struct_out = ((type_ids == 1) & (w12_ntr >= 3) & (w12_cv >= 0.0) & (w12_cv <= 0.25)).astype(np.int8)
    acm_all = X5_df['amt_to_clean_mod_med'].values.astype(np.float64)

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
    h6_in_list, h6_out_list, h6_rat_list, h6_dt_list, h6_bn_list, h6_acct_list = [], [], [], [], [], []

    for acct_id, grp in cand.groupby('acct', sort=False):
        if len(grp) == 1:
            r0 = grp.iloc[0]
            if float(r0['h_cost']) < MAX_ACCEPT_COST:
                h6_in_list.append(int(r0['in_rid']))
                h6_out_list.append(int(r0['out_rid']))
                h6_rat_list.append(float(r0['ratio']))
                h6_dt_list.append(float(r0['dt']))
                h6_bn_list.append(int(r0['both_eff_new']))
                h6_acct_list.append(int(acct_id))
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
                h6_in_list.append(ir)
                h6_out_list.append(orid)
                h6_rat_list.append(rat)
                h6_dt_list.append(dtv)
                h6_bn_list.append(bnv)
                h6_acct_list.append(int(acct_id))

    h6_in_arr = np.array(h6_in_list, dtype=np.int32)
    h6_out_arr = np.array(h6_out_list, dtype=np.int32)
    h6_rat_arr = np.array(h6_rat_list, dtype=np.float32)
    h6_dt_arr = np.array(h6_dt_list, dtype=np.float32)
    h6_bn_arr = np.array(h6_bn_list, dtype=np.int8)
    h6_acct_arr = np.array(h6_acct_list, dtype=np.int64)

    hung6_next_tx = np.full(n_all, -1, dtype=np.int32)
    hung6_prev_tx = np.full(n_all, -1, dtype=np.int32)
    hung6_fwd_ratio = np.full(n_all, -1.0, dtype=np.float32)
    hung6_fwd_dt = np.full(n_all, -1.0, dtype=np.float32)
    hung6_fwd_eff_bn = np.zeros(n_all, dtype=np.int8)
    hung6_bwd_ratio = np.full(n_all, -1.0, dtype=np.float32)
    hung6_bwd_dt = np.full(n_all, -1.0, dtype=np.float32)
    hung6_bwd_eff_bn = np.zeros(n_all, dtype=np.int8)

    if len(h6_in_arr) > 0:
        hung6_next_tx[h6_in_arr] = h6_out_arr
        hung6_prev_tx[h6_out_arr] = h6_in_arr
        hung6_fwd_ratio[h6_in_arr] = h6_rat_arr
        hung6_fwd_dt[h6_in_arr] = h6_dt_arr
        hung6_fwd_eff_bn[h6_in_arr] = h6_bn_arr
        hung6_bwd_ratio[h6_out_arr] = h6_rat_arr
        hung6_bwd_dt[h6_out_arr] = h6_dt_arr
        hung6_bwd_eff_bn[h6_out_arr] = h6_bn_arr

    hung6_comp_in_tight = np.zeros(n_all, dtype=np.float32)
    vhn6 = hung6_next_tx >= 0
    if np.any(vhn6):
        hung6_comp_in_tight[vhn6] = np.maximum(
            pd.Series(hung6_next_tx[vhn6]).map(in_per_out_tight).fillna(1).values - 1.0, 0.0
        ).astype(np.float32)

    hung6_comp_out_tight = np.zeros(n_all, dtype=np.float32)
    vhp6 = hung6_prev_tx >= 0
    if np.any(vhp6):
        hung6_comp_out_tight[vhp6] = np.maximum(
            pd.Series(hung6_prev_tx[vhp6]).map(out_per_in_tight).fillna(1).values - 1.0, 0.0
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
    # 4. HYBRID CITIZEN VS DEDICATED MULE STRUCTURAL PURITY
    # =========================================================================
    is_rep_pay = ((types == 'PAYMENT') & (pspan > 24.0)).astype(np.int32)
    is_clean_tx = ((types == 'CASH_IN') | (types == 'DEBIT') | (is_rep_pay == 1)).astype(np.int32)

    clean_acct_counts = pd.Series(is_clean_tx).groupby(origs).sum()
    orig_clean_tx_cnt = pd.Series(origs).map(clean_acct_counts).fillna(0.0).values.astype(np.float32)
    dest_clean_tx_cnt = pd.Series(dests).map(clean_acct_counts).fillna(0.0).values.astype(np.float32)

    bn6_mask = (h6_bn_arr == 1)
    if np.any(bn6_mask):
        pt6_mule_vc = pd.Series(h6_acct_arr[bn6_mask]).value_counts()
        orig_n_tight_pt = pd.Series(origs).map(pt6_mule_vc).fillna(0.0).values.astype(np.float32)
        dest_n_tight_pt = pd.Series(dests).map(pt6_mule_vc).fillna(0.0).values.astype(np.float32)
    else:
        orig_n_tight_pt = np.zeros(n_all, dtype=np.float32)
        dest_n_tight_pt = np.zeros(n_all, dtype=np.float32)

    orig_nt = np.maximum(X5_df['orig_n_total'].values.astype(np.float32), 1.0)
    dest_nt = np.maximum(X5_df['dest_n_total'].values.astype(np.float32), 1.0)

    orig_clean_channel_share = (orig_clean_tx_cnt / orig_nt).astype(np.float32)
    dest_clean_channel_share = (dest_clean_tx_cnt / dest_nt).astype(np.float32)
    orig_structural_mule_purity = (orig_n_tight_pt / orig_nt).astype(np.float32)
    dest_structural_mule_purity = (dest_n_tight_pt / dest_nt).astype(np.float32)

    # LOEO tight mule episodes (hung6 both_eff_new == 1 & not structuring)
    is_tight_anom_pt = (h6_bn_arr == 1) & (X5_df['pt_out_is_structuring'].values[h6_in_arr] == 0)
    pm6_accts = h6_acct_arr[is_tight_anom_pt]
    pm6_steps = steps[h6_in_arr[is_tight_anom_pt]]
    _, _, orig_loeo_tight_mule_eps = _count_episodes_and_loeo(pm6_accts, pm6_steps, origs, steps, 30, 36)
    _, _, dest_loeo_tight_mule_eps = _count_episodes_and_loeo(pm6_accts, pm6_steps, dests, steps, 30, 36)

    orig_loeo_mule_purity = (orig_loeo_tight_mule_eps / np.log1p(orig_nt + 2.0)).astype(np.float32)
    dest_loeo_mule_purity = (dest_loeo_tight_mule_eps / np.log1p(dest_nt + 2.0)).astype(np.float32)

    # Guard specifically against routine daytime citizen transfers hitting hybrid citizen-mules!
    is_linked6 = (hung6_next_tx >= 0) | (hung6_prev_tx >= 0)
    sender_idx = np.where(hung6_prev_tx >= 0, np.maximum(hung6_prev_tx, 0), np.arange(n_all, dtype=np.int32))
    mule_clean_share = np.where(is_tr, dest_clean_channel_share, orig_clean_channel_share)
    mule_nt = np.where(is_tr, dest_nt, orig_nt)
    sender_hdist0 = (X5_df['orig_min_dist_clean_h'].values[sender_idx] == 0).astype(np.float32)
    sender_otm = X5_df['amt_to_cot_max_loo'].values[sender_idx].astype(np.float32)
    hybrid_citizen_routine_pt_guard = np.where(
        is_linked6 & (is_tr | is_co),
        mule_clean_share * np.log1p(mule_nt) * sender_hdist0 * np.maximum(1.2 - sender_otm, 0.0),
        0.0
    ).astype(np.float32)

    # =========================================================================
    # 5. SOLO-ATO Q75 RATIO, OFF-HOUR SHOCKS & PARTNER BELIEF FEATURES
    # =========================================================================
    orig_clean_ot_q75_loo, amt_to_cot_q75_loo = _compute_exact_loo_q75(
        origs, type_ids, amts, pspan, X5_df['clean_mod_med'].values.astype(np.float64)
    )

    hdist_t = X5_df['type_min_dist_clean_h'].values.astype(np.float32)
    cash_conc = np.maximum(X5_df['orig_cash_agent_conc'].values.astype(np.float32), 0.0)
    amt_b72 = np.maximum(X5_df['amt_to_cust_in_b72'].values.astype(np.float32), 0.0)
    acm_pos = np.maximum(acm_all.astype(np.float32), 0.0)

    solo_off_hour_med_shock = (
        is_eff_new_pair.astype(np.float32) * np.log1p(acm_pos) * (1.0 + 0.45 * hdist_t) * np.log1p(cash_conc + 0.5)
    ).astype(np.float32)
    solo_wallet_drain_shock = (
        is_eff_new_pair.astype(np.float32) * np.log1p(amt_b72) * np.log1p(acm_pos)
    ).astype(np.float32)

    # Tight ratio indicator & deviation
    hung6_in_tight_90_995 = (
        ((hung6_fwd_ratio >= 0.90) & (hung6_fwd_ratio <= 0.995)) |
        ((hung6_bwd_ratio >= 0.90) & (hung6_bwd_ratio <= 0.995))
    ).astype(np.int8)

    d_f = np.where(hung6_fwd_ratio > 0, np.abs(hung6_fwd_ratio - 0.952), 99.0)
    d_b = np.where(hung6_bwd_ratio > 0, np.abs(hung6_bwd_ratio - 0.952), 99.0)
    d_min = np.minimum(d_f, d_b)
    hung6_skim_dev_952 = np.where(d_min < 50.0, d_min, -1.0).astype(np.float32)

    ato_arr = X5_df['ato_solo_score'].values.astype(np.float32)
    hung6_up_acm = np.where(vhp6, acm_all[np.maximum(hung6_prev_tx, 0)], -1.0).astype(np.float32)
    hung6_up_hdist = np.where(vhp6, hdist_t[np.maximum(hung6_prev_tx, 0)], -1.0).astype(np.float32)
    hung6_up_ato = np.where(vhp6, ato_arr[np.maximum(hung6_prev_tx, 0)], -1.0).astype(np.float32)

    sm_partners = np.column_stack([split_p1, split_p2, merge_p1, merge_p2])
    has_sm = np.any(sm_partners >= 0, axis=1)
    sm_acm = np.where(sm_partners >= 0, acm_all[np.maximum(sm_partners, 0)], -1.0).max(axis=1)
    sm_ato = np.where(sm_partners >= 0, ato_arr[np.maximum(sm_partners, 0)], -1.0).max(axis=1)
    split_merge_partner_max_acm = np.where(has_sm, sm_acm, -1.0).astype(np.float32)
    split_merge_partner_max_ato = np.where(has_sm, sm_ato, -1.0).astype(np.float32)

    add_v6 = pd.DataFrame({
        'pair_ci_deb_cnt': pair_ci_deb_cnt,
        'pair_unlinked_clean_cnt': pair_unlinked_clean_cnt,
        'is_fraud_only_repeat_agent': is_fraud_only_repeat_agent,
        'is_eff_new_pair': is_eff_new_pair,
        'hung6_fwd_ratio': hung6_fwd_ratio,
        'hung6_fwd_dt': hung6_fwd_dt,
        'hung6_fwd_eff_bn': hung6_fwd_eff_bn,
        'hung6_bwd_ratio': hung6_bwd_ratio,
        'hung6_bwd_dt': hung6_bwd_dt,
        'hung6_bwd_eff_bn': hung6_bwd_eff_bn,
        'hung6_in_tight_90_995': hung6_in_tight_90_995,
        'hung6_skim_dev_952': hung6_skim_dev_952,
        'hung6_comp_in_tight': hung6_comp_in_tight,
        'hung6_comp_out_tight': hung6_comp_out_tight,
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
        'orig_clean_ot_q75_loo': orig_clean_ot_q75_loo,
        'amt_to_cot_q75_loo': amt_to_cot_q75_loo,
        'solo_off_hour_med_shock': solo_off_hour_med_shock,
        'solo_wallet_drain_shock': solo_wallet_drain_shock,
        'hung6_up_acm': hung6_up_acm,
        'hung6_up_hdist': hung6_up_hdist,
        'hung6_up_ato': hung6_up_ato,
        'split_merge_partner_max_acm': split_merge_partner_max_acm,
        'split_merge_partner_max_ato': split_merge_partner_max_ato,
    })

    n_nan = int(add_v6.isna().sum().sum())
    n_inf = int(np.isinf(add_v6.to_numpy(dtype=np.float64)).sum())
    assert n_nan == 0 and n_inf == 0, f"Invalid values in v6 addons: nan={n_nan}, inf={n_inf}"

    X6 = pd.concat([X5_df.reset_index(drop=True), add_v6], axis=1)

    links6 = links4_df.copy().reset_index(drop=True)
    links6['hung6_next_tx'] = hung6_next_tx
    links6['hung6_prev_tx'] = hung6_prev_tx
    links6['hung6_fwd_ratio'] = hung6_fwd_ratio
    links6['hung6_fwd_dt'] = hung6_fwd_dt
    links6['hung6_fwd_eff_bn'] = hung6_fwd_eff_bn
    links6['hung6_bwd_ratio'] = hung6_bwd_ratio
    links6['hung6_bwd_dt'] = hung6_bwd_dt
    links6['hung6_bwd_eff_bn'] = hung6_bwd_eff_bn
    links6['split_p1'] = split_p1
    links6['split_p2'] = split_p2
    links6['merge_p1'] = merge_p1
    links6['merge_p2'] = merge_p2

    if verbose:
        print(
            f"Built v6 features & links in {time.time() - t0:.1f}s: X6={X6.shape}, "
            f"hung6_edges={len(h6_in_arr)}, fraud_only_rep_agents={is_fraud_only_repeat_agent.sum()}, "
            f"splits={(split_p1 >= 0).sum()}, merges={(merge_p1 >= 0).sum()}",
            flush=True,
        )
    return X6, links6


def main():
    tr = pd.read_csv(f"{DATA_DIR}/train.csv")
    te = pd.read_csv(f"{DATA_DIR}/test.csv")
    cols = ['step', 'type', 'amount', 'nameOrig', 'nameDest']
    full_df = pd.concat([tr[cols], te[cols]], ignore_index=True)

    X5 = pl.read_parquet(f"{DATA_DIR}/features_v5_champ.parquet").to_pandas()
    links4 = pl.read_parquet(f"{DATA_DIR}/graph_links_v4.parquet").to_pandas()

    X6, links6 = build_v6_features_and_links(full_df, X5, links4, verbose=True)

    # Mandatory verification on tid=316277 (gid=1083507) vs citizen tid=46937 (gid=814167)
    n_tr = len(tr)
    gid_mule = n_tr + 316277
    gid_cit = n_tr + 46937
    print(
        f"Check tid=316277 (gid={gid_mule}): is_fraud_only_repeat_agent={X6['is_fraud_only_repeat_agent'].iloc[gid_mule]}, "
        f"is_eff_new_pair={X6['is_eff_new_pair'].iloc[gid_mule]}, hung6_prev_tx={links6['hung6_prev_tx'].iloc[gid_mule]}, "
        f"hung6_bwd_eff_bn={links6['hung6_bwd_eff_bn'].iloc[gid_mule]}",
        flush=True,
    )
    print(
        f"Check tid=46937  (gid={gid_cit}): is_fraud_only_repeat_agent={X6['is_fraud_only_repeat_agent'].iloc[gid_cit]}, "
        f"is_eff_new_pair={X6['is_eff_new_pair'].iloc[gid_cit]}, hung6_prev_tx={links6['hung6_prev_tx'].iloc[gid_cit]}",
        flush=True,
    )
    assert X6['is_eff_new_pair'].iloc[gid_mule] == 1, "Expected tid=316277 to have is_eff_new_pair == 1!"
    assert X6['is_eff_new_pair'].iloc[gid_cit] == 0, "Expected citizen tid=46937 to have is_eff_new_pair == 0!"

    pl.from_pandas(X6).write_parquet(f"{DATA_DIR}/features_v6_champ.parquet")
    pl.from_pandas(links6).write_parquet(f"{DATA_DIR}/graph_links_v6.parquet")
    print("Saved data/features_v6_champ.parquet and data/graph_links_v6.parquet!", flush=True)


if __name__ == '__main__':
    main()
