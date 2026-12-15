import time
import numpy as np
import pandas as pd
import polars as pl

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"


def compute_mule_companion_windows(
    full: pd.DataFrame, X4: pd.DataFrame, links4: pd.DataFrame
) -> dict[str, np.ndarray]:
    """
    Aggregates incoming-sender anomaly statistics across OTHER non-structuring `both_new == 1`
    pass-through events on the same mule within +-24h and +-48h.
    Directly exposes multi-victim stealth mules (e.g., 62979922) to earlier/later victims.
    """
    n = len(full)
    steps = full['step'].values.astype(np.int64)
    origs = full['nameOrig'].values.astype(np.int64)
    dests = full['nameDest'].values.astype(np.int64)
    t_arr = full['type'].values

    hn = links4['hung_next_tx'].values
    is_bn_edge = (hn >= 0) & (X4['hung_fwd_bn'].values == 1) & (X4['pt_out_is_structuring'].values == 0)
    e_in = np.flatnonzero(is_bn_edge)
    e_out = hn[e_in]
    e_mule = dests[e_in]
    e_step = steps[e_in]

    acm_arr = X4['amt_to_clean_mod_med'].values
    otm_arr = X4['amt_to_cot_max_loo'].values
    hd_arr = X4['type_min_dist_clean_h'].values
    ato_arr = X4['ato_solo_score'].values

    e_acm = acm_arr[e_in].astype(np.float32)
    e_otm = otm_arr[e_in].astype(np.float32)
    e_hd = hd_arr[e_in].astype(np.float32)
    e_ato = ato_arr[e_in].astype(np.float32)

    order = np.lexsort((e_step, e_mule))
    em = e_mule[order]
    es = e_step[order]
    ei = e_in[order]
    eo = e_out[order]
    ea = e_acm[order]
    et = e_otm[order]
    eh = e_hd[order]
    escore = e_ato[order]
    ekeys = em * 10000 + es

    def query_side(q_accts: np.ndarray, active_mask: np.ndarray, half_w: int):
        mx_acm = np.full(n, -1.0, dtype=np.float32)
        mx_otm = np.full(n, -1.0, dtype=np.float32)
        mx_hd = np.full(n, -1.0, dtype=np.float32)
        mx_ato = np.full(n, -1.0, dtype=np.float32)
        cnt_oth = np.zeros(n, dtype=np.float32)

        q_idx = np.flatnonzero(active_mask)
        qa = q_accts[q_idx]
        qs = steps[q_idx]
        L = np.searchsorted(ekeys, qa * 10000 + (qs - half_w), side='left')
        R = np.searchsorted(ekeys, qa * 10000 + (qs + half_w), side='right')

        hit = np.flatnonzero(R > L)
        for pos in hit:
            r = q_idx[pos]
            l_i, r_i = L[pos], R[pos]
            m1, m2, m3, m4 = -1.0, -1.0, -1.0, -1.0
            c = 0.0
            for k in range(l_i, r_i):
                if ei[k] != r and eo[k] != r:
                    c += 1.0
                    if ea[k] > m1:
                        m1 = ea[k]
                    if et[k] > m2:
                        m2 = et[k]
                    if eh[k] > m3:
                        m3 = eh[k]
                    if escore[k] > m4:
                        m4 = escore[k]
            if c > 0.0:
                mx_acm[r] = m1
                mx_otm[r] = m2
                mx_hd[r] = m3
                mx_ato[r] = m4
                cnt_oth[r] = c
        return mx_acm, mx_otm, mx_hd, mx_ato, cnt_oth

    is_tr = t_arr == 'TRANSFER'
    is_tc = (t_arr == 'TRANSFER') | (t_arr == 'CASH_OUT')

    d24_a, _, _, _, d24_c = query_side(dests, is_tr, 24)
    o24_a, _, _, _, o24_c = query_side(origs, is_tc, 24)

    d48_a, d48_t, d48_h, d48_s, d48_c = query_side(dests, is_tr, 48)
    o48_a, o48_t, o48_h, o48_s, o48_c = query_side(origs, is_tc, 48)

    # Combine role-consistent mule view: on TRANSFER use `dest` (receiver=mule) fallback `orig`; on CASH_OUT use `orig` (withdrawer=mule)
    def combine_m(dv, ov):
        return np.where(is_tr & (dv >= 0), dv, ov).astype(np.float32)

    return {
        'mule_w24_max_in_acm': combine_m(d24_a, o24_a),
        'mule_w48_max_in_acm': combine_m(d48_a, o48_a),
        'mule_w48_max_in_otmax': combine_m(d48_t, o48_t),
        'mule_w48_max_in_hdist': combine_m(d48_h, o48_h),
        'mule_w48_max_in_ato': combine_m(d48_s, o48_s),
        'mule_w24_comp_cnt': np.where(is_tr & (d24_c > 0), d24_c, o24_c).astype(np.float32),
        'mule_w48_comp_cnt': np.where(is_tr & (d48_c > 0), d48_c, o48_c).astype(np.float32),
    }


def compute_stationary_wallet_ratios(full: pd.DataFrame, X4: pd.DataFrame) -> dict[str, np.ndarray]:
    """
    Strictly bounded lookback (<= 72h) and forward (<= 24h) customer inflow ratios.
    Zero step-0 cumulative drift! Only counts customer-side inflows:
      CASH_IN (nameOrig) and TRANSFER (nameDest).
    """
    steps = full['step'].values.astype(np.int64)
    types = full['type'].values
    amts = full['amount'].values.astype(np.float64)
    origs = full['nameOrig'].values.astype(np.int64)
    dests = full['nameDest'].values.astype(np.int64)

    is_ci = types == 'CASH_IN'
    is_tr = types == 'TRANSFER'

    ev_acct = np.concatenate([origs[is_ci], dests[is_tr]]).astype(np.int64)
    ev_step = np.concatenate([steps[is_ci], steps[is_tr]]).astype(np.int64)
    ev_amt = np.concatenate([amts[is_ci], amts[is_tr]]).astype(np.float64)

    order = np.lexsort((ev_step, ev_acct))
    ea = ev_acct[order]
    es = ev_step[order]
    ew = ev_amt[order]
    keys = ea * 10000 + es
    cs = np.concatenate(([0.0], np.cumsum(ew)))

    before = np.searchsorted(keys, origs * 10000 + steps, side='left')
    lo24 = np.searchsorted(keys, origs * 10000 + (steps - 24), side='left')
    lo72 = np.searchsorted(keys, origs * 10000 + (steps - 72), side='left')
    cust_in_b24 = (cs[before] - cs[lo24]).astype(np.float32)
    cust_in_b72 = (cs[before] - cs[lo72]).astype(np.float32)

    after = np.searchsorted(keys, origs * 10000 + steps, side='right')
    hi24 = np.searchsorted(keys, origs * 10000 + (steps + 24), side='right')
    cust_in_f24 = (cs[hi24] - cs[after]).astype(np.float32)

    # Bounded hours since last strictly earlier customer inflow (capped at 72h -> zero horizon edge bias!)
    pos = before - 1
    pos_c = np.maximum(pos, 0)
    valid = (pos >= 0) & (ea[pos_c] == origs)
    dt_last = np.where(valid, steps - es[pos_c], 72)
    h_since_cust_in_cap72 = np.minimum(dt_last, 72).astype(np.float32)

    cm_med = X4['clean_mod_med'].values.astype(np.float64)
    return {
        'cust_in_b24': cust_in_b24,
        'cust_in_b72': cust_in_b72,
        'cust_in_f24': cust_in_f24,
        'amt_to_cust_in_b24': (amts / (cust_in_b24 + cm_med + 1.0)).astype(np.float32),
        'amt_to_cust_in_b72': (amts / (cust_in_b72 + 3.0 * cm_med + 1.0)).astype(np.float32),
        'cust_f24_replenish_ratio': (cust_in_f24 / (amts + 1.0)).astype(np.float32),
        'h_since_cust_in_cap72': h_since_cust_in_cap72,
    }


def compute_split_merge_flags(full: pd.DataFrame, X4: pd.DataFrame) -> dict[str, np.ndarray]:
    n = len(full)
    rid = np.arange(n, dtype=np.int32)
    steps = full['step'].values.astype(np.int64)
    types = full['type'].values
    amts = full['amount'].values.astype(np.float64)
    origs = full['nameOrig'].values.astype(np.int64)
    dests = full['nameDest'].values.astype(np.int64)
    pspan = X4['pair_undir_span'].values

    new_tr_in = (types == 'TRANSFER') & (pspan <= 24)
    new_out = np.isin(types, ['TRANSFER', 'CASH_OUT']) & (pspan <= 24)
    ins = pd.DataFrame({'in_rid': rid[new_tr_in], 'acct': dests[new_tr_in], 'in_step': steps[new_tr_in], 'in_amt': amts[new_tr_in]})
    outs = pd.DataFrame({'out_rid': rid[new_out], 'acct': origs[new_out], 'out_step': steps[new_out], 'out_amt': amts[new_out]})

    c = ins.merge(outs, on='acct')
    dt = c['out_step'] - c['in_step']
    c = c[(dt >= 0) & (dt <= 24) & (c['out_amt'] < c['in_amt'] * 1.005)].copy()

    split_in = np.zeros(n, dtype=np.float32)
    split_out = np.zeros(n, dtype=np.float32)
    merge_in = np.zeros(n, dtype=np.float32)
    merge_out = np.zeros(n, dtype=np.float32)

    a = c[['in_rid', 'in_amt', 'out_rid', 'out_amt']]
    pair = a.merge(a, on=['in_rid', 'in_amt'], suffixes=('_1', '_2'))
    pair = pair[pair['out_rid_1'] < pair['out_rid_2']]
    r1 = (pair['out_amt_1'] + pair['out_amt_2']) / pair['in_amt']
    pair = pair[(r1 >= 0.85) & (r1 <= 1.005)]
    split_in[pair['in_rid'].values] = 1.0
    split_out[pair['out_rid_1'].values] = 1.0
    split_out[pair['out_rid_2'].values] = 1.0

    b = c[['out_rid', 'out_amt', 'in_rid', 'in_amt']]
    pair2 = b.merge(b, on=['out_rid', 'out_amt'], suffixes=('_1', '_2'))
    pair2 = pair2[pair2['in_rid_1'] < pair2['in_rid_2']]
    r2 = pair2['out_amt'] / (pair2['in_amt_1'] + pair2['in_amt_2'])
    pair2 = pair2[(r2 >= 0.85) & (r2 <= 1.005)]
    merge_out[pair2['out_rid'].values] = 1.0
    merge_in[pair2['in_rid_1'].values] = 1.0
    merge_in[pair2['in_rid_2'].values] = 1.0

    return {
        'pt_split_in': split_in,
        'pt_split_out': split_out,
        'pt_merge_in': merge_in,
        'pt_merge_out': merge_out,
    }


def compute_solo_surprise_composites(full: pd.DataFrame, X4: pd.DataFrame) -> dict[str, np.ndarray]:
    n = len(full)
    steps = full['step'].values.astype(np.int64)
    types = full['type'].values
    origs = full['nameOrig'].values.astype(np.int64)

    # Time to nearest OTHER CASH_OUT by nameOrig (capped at 240h)
    is_co = (types == 'CASH_OUT')
    co_idx = np.flatnonzero(is_co)
    co_a = origs[co_idx]
    co_s = steps[co_idx]
    ord_co = np.lexsort((co_s, co_a))
    ca, cs_step = co_a[ord_co], co_s[ord_co]
    ckeys = ca * 10000 + cs_step

    # For all rows, distance to nearest strictly earlier and strictly later CASH_OUT of orig!
    pos_l = np.searchsorted(ckeys, origs * 10000 + steps, side='left') - 1
    pos_lc = np.maximum(pos_l, 0)
    ok_l = (pos_l >= 0) & (ca[pos_lc] == origs)
    dt_prev_co = np.where(ok_l, steps - cs_step[pos_lc], 240.0)

    pos_r = np.searchsorted(ckeys, origs * 10000 + steps, side='right')
    pos_rc = np.minimum(pos_r, len(ca) - 1)
    ok_r = (pos_r < len(ca)) & (ca[pos_rc] == origs)
    dt_next_co = np.where(ok_r, cs_step[pos_rc] - steps, 240.0)

    co_interarrival_min = np.minimum(np.minimum(dt_prev_co, dt_next_co), 240.0).astype(np.float32)

    z_cot = np.maximum(X4['log_amt_z_cot_loo'].values, 0.0)
    t_hdist = X4['type_min_dist_clean_h'].values
    c_dist = X4['orig_hour_circ_dist'].values
    joint_personal_chisq = (z_cot ** 2 + (t_hdist / 2.5) ** 2 + (c_dist / 3.5) ** 2).astype(np.float32)

    is_np = X4['is_new_pair_24h'].values
    loy = np.maximum(X4['orig_mod_loyalty_loo'].values, 0.0)
    conc = np.maximum(X4['orig_cash_agent_conc'].values, 0.0)
    ot_max = np.maximum(X4['amt_to_cot_max_loo'].values, 0.0)
    solo_loyal_agent_shock = (is_np * loy * np.log1p(conc) * np.log1p(ot_max)).astype(np.float32)

    return {
        'co_interarrival_min': co_interarrival_min,
        'joint_personal_chisq': joint_personal_chisq,
        'solo_loyal_agent_shock': solo_loyal_agent_shock,
    }


def main():
    t0 = time.time()
    tr = pd.read_csv(f"{DATA_DIR}/train.csv")
    te = pd.read_csv(f"{DATA_DIR}/test.csv")
    cols = ['step', 'type', 'amount', 'nameOrig', 'nameDest']
    full = pd.concat([tr[cols], te[cols]], ignore_index=True)

    X4 = pl.read_parquet(f"{DATA_DIR}/features_v4_base.parquet").to_pandas()
    links4 = pl.read_parquet(f"{DATA_DIR}/graph_links_v4.parquet").to_pandas()

    add_dict = {}
    add_dict.update(compute_mule_companion_windows(full, X4, links4))
    add_dict.update(compute_stationary_wallet_ratios(full, X4))
    add_dict.update(compute_split_merge_flags(full, X4))
    add_dict.update(compute_solo_surprise_composites(full, X4))

    add_df = pd.DataFrame(add_dict)
    n_nan = int(add_df.isna().sum().sum())
    n_inf = int(np.isinf(add_df.to_numpy()).sum())
    assert n_nan == 0 and n_inf == 0, f"Invalid values in v5 addons: nan={n_nan}, inf={n_inf}"

    X5_champ = pd.concat([X4, add_df], axis=1)
    pl.from_pandas(X5_champ).write_parquet(f"{DATA_DIR}/features_v5_champ.parquet")
    print(f"Saved data/features_v5_champ.parquet: shape={X5_champ.shape}, added={add_df.shape[1]} zero-drift cols in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
