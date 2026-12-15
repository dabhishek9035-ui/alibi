import os
import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
import xgboost as xgb
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import logit, expit
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from validation import assign_time_folds, evaluate_predictions, CANDIDATE_TYPES, N_FOLDS
from reputation_v4 import compute_nested_reputation_v4

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"


def safe_logit(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    return logit(np.clip(p, eps, 1.0 - eps)).astype(np.float32)


def _window_sum_and_loo_max(keys: np.ndarray, accts: np.ndarray, steps: np.ndarray,
                            vals: np.ndarray, w_left: int, w_right: int):
    low_keys = accts * 10000 + (steps - w_left)
    high_keys = accts * 10000 + (steps + w_right)
    L = np.searchsorted(keys, low_keys, side='left')
    R = np.searchsorted(keys, high_keys, side='right')

    cs = np.empty(len(vals) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(vals, out=cs[1:])

    sum_other = np.maximum((cs[R] - cs[L]) - vals, 0.0).astype(np.float32)
    max_other = np.zeros(len(vals), dtype=np.float32)
    multi = np.flatnonzero((R - L) > 1)
    for idx in multi:
        seg = vals[L[idx]:R[idx]]
        rel = idx - L[idx]
        if rel == 0:
            max_other[idx] = seg[1:].max()
        elif rel == len(seg) - 1:
            max_other[idx] = seg[:-1].max()
        else:
            max_other[idx] = max(seg[:rel].max(), seg[rel + 1:].max())
    return sum_other, max_other


def _customer_only_windows_and_30d(
    df_full: pd.DataFrame, p_vec: np.ndarray, links: pd.DataFrame
) -> dict[str, np.ndarray]:
    """
    FIXES v4 Cash-Agent/Merchant contamination permanently:
    Customer/Mule events collect ONLY `nameOrig` on TRANSFER|CASH_OUT and `nameDest` ONLY on TRANSFER!
    Computes exact leave-self-and-1hop-partner-out summaries across +-24h, +-96h, AND full 30 days (0..719)
    plus distinct >36h-separated high-confidence episode counts (`p > 0.80`) outside `+-30h` of self!
    """
    n = len(df_full)
    t_arr = df_full['type'].values
    steps = df_full['step'].values.astype(np.int64)
    origs = df_full['nameOrig'].values.astype(np.int64)
    dests = df_full['nameDest'].values.astype(np.int64)
    hp = links['hung_prev_tx'].values
    hn = links['hung_next_tx'].values

    m_tc = ((t_arr == 'TRANSFER') | (t_arr == 'CASH_OUT')) & (p_vec > 0.002)
    m_tr = (t_arr == 'TRANSFER') & (p_vec > 0.002)
    r_tc = np.flatnonzero(m_tc)
    r_tr = np.flatnonzero(m_tr)

    ev_df = pd.DataFrame({
        'acct': np.concatenate([origs[r_tc], dests[r_tr]]).astype(np.int64),
        'step': np.concatenate([steps[r_tc], steps[r_tr]]).astype(np.int64),
        'rid': np.concatenate([r_tc, r_tr]).astype(np.int32),
        'p': np.concatenate([p_vec[r_tc], p_vec[r_tr]]).astype(np.float32),
    }).drop_duplicates(['acct', 'rid']).sort_values(['acct', 'step', 'rid'])

    ea = ev_df['acct'].values
    es = ev_df['step'].values
    er = ev_df['rid'].values
    ep = ev_df['p'].values
    ekeys = ea * 10000 + es

    # Pre-index per-account slice [acct_lo, acct_hi] for 30d queries!
    # Separate high-confidence events (`p > 0.80`) clustered into >36h distinct episodes for fast episode counting
    hi_m = ep > 0.80
    ea_h, es_h, er_h = ea[hi_m], es[hi_m], er[hi_m]
    ek_h = ea_h * 10000 + es_h

    def query_cust_side(q_accts: np.ndarray, q_active: np.ndarray):
        w24_mx = np.full(n, -1.0 if not np.all(q_active) else 0.0, dtype=np.float32)
        w96_mx = np.full(n, -1.0 if not np.all(q_active) else 0.0, dtype=np.float32)
        all_mx = np.full(n, -1.0 if not np.all(q_active) else 0.0, dtype=np.float32)
        all_top2 = np.full(n, -1.0 if not np.all(q_active) else 0.0, dtype=np.float32)
        all_sum20 = np.full(n, -1.0 if not np.all(q_active) else 0.0, dtype=np.float32)
        all_eps80 = np.full(n, -1.0 if not np.all(q_active) else 0.0, dtype=np.float32)

        q_idx = np.flatnonzero(q_active)
        qa = q_accts[q_idx]
        qs = steps[q_idx]

        L_all = np.searchsorted(ekeys, qa * 10000 - 1, side='right')
        R_all = np.searchsorted(ekeys, qa * 10000 + 9999, side='right')

        hit = np.flatnonzero(R_all > L_all)
        for pos in hit:
            i = q_idx[pos]
            si = qs[pos]
            l_i, r_i = L_all[pos], R_all[pos]
            p_prev, p_next = hp[i], hn[i]
            m24, m96, m1, m2, s20 = 0.0, 0.0, 0.0, 0.0, 0.0
            for k in range(l_i, r_i):
                rk = er[k]
                if rk == i or rk == p_prev or rk == p_next:
                    continue
                vk = ep[k]
                dt = abs(int(es[k]) - int(si))
                if dt <= 24 and vk > m24:
                    m24 = vk
                if dt <= 96 and vk > m96:
                    m96 = vk
                if vk > 0.20:
                    s20 += vk
                if vk >= m1:
                    m2 = m1
                    m1 = vk
                elif vk > m2:
                    m2 = vk
            w24_mx[i] = m24
            w96_mx[i] = m96
            all_mx[i] = m1
            all_top2[i] = m2
            all_sum20[i] = s20

        # Distinct >36h-separated episodes with p > 0.80 strictly outside +-30h of self
        Lh = np.searchsorted(ek_h, qa * 10000 - 1, side='right')
        Rh = np.searchsorted(ek_h, qa * 10000 + 9999, side='right')
        hit_h = np.flatnonzero(Rh > Lh)
        for pos in hit_h:
            i = q_idx[pos]
            si = int(qs[pos])
            p_prev, p_next = hp[i], hn[i]
            ep_cnt = 0
            last_s = -9999
            for k in range(Lh[pos], Rh[pos]):
                rk = er_h[k]
                if rk == i or rk == p_prev or rk == p_next:
                    continue
                sk = int(es_h[k])
                if abs(sk - si) <= 30:
                    continue
                if sk - last_s > 36:
                    ep_cnt += 1
                last_s = sk
            all_eps80[i] = float(ep_cnt)

        # Initialize active zeros cleanly where no >0.80 event matched
        if not np.all(q_active):
            all_eps80[q_active & (all_eps80 < 0)] = 0.0
        return w24_mx, w96_mx, all_mx, all_top2, all_sum20, all_eps80

    is_cand = (t_arr == 'PAYMENT') | (t_arr == 'TRANSFER') | (t_arr == 'CASH_OUT')
    is_tr = (t_arr == 'TRANSFER')
    is_co = (t_arr == 'CASH_OUT')

    ow24, ow96, om1, om2, os20, oep = query_cust_side(origs, is_cand)
    dw24, dw96, dm1, dm2, ds20, dep = query_cust_side(dests, is_tr)

    # Role-matched MULE 30-day other-episode max & episode count:
    # On TRANSFER (orig -> mule), mule is `dest` (`dm1`); on CASH_OUT (mule -> agent), mule is `orig` (`om1`)!
    mule_other_30d_max = np.where(is_tr, dm1, np.where(is_co, om1, -1.0)).astype(np.float32)
    mule_other_30d_eps = np.where(is_tr, dep, np.where(is_co, oep, -1.0)).astype(np.float32)

    chain_mule_30d_max = mule_other_30d_max.copy()
    chain_mule_30d_eps = mule_other_30d_eps.copy()
    for _ in range(1):
        vf = (hn >= 0) & (is_tr | is_co)
        vb = (hp >= 0) & (is_tr | is_co)
        chain_mule_30d_max[vf] = np.maximum(chain_mule_30d_max[vf], mule_other_30d_max[hn[vf]])
        chain_mule_30d_max[vb] = np.maximum(chain_mule_30d_max[vb], mule_other_30d_max[hp[vb]])
        chain_mule_30d_eps[vf] = np.maximum(chain_mule_30d_eps[vf], mule_other_30d_eps[hn[vf]])
        chain_mule_30d_eps[vb] = np.maximum(chain_mule_30d_eps[vb], mule_other_30d_eps[hp[vb]])

    return {
        'cust_orig_w24_max': ow24,
        'cust_orig_w96_max': ow96,
        'cust_orig_all30d_max': om1,
        'cust_orig_all30d_top2': om2,
        'cust_orig_all30d_sum_gt20': os20,
        'cust_orig_all30d_eps_gt80': oep,
        'cust_dest_w24_max': dw24,
        'cust_dest_w96_max': dw96,
        'cust_dest_all30d_max': dm1,
        'cust_dest_all30d_top2': dm2,
        'cust_dest_all30d_sum_gt20': ds20,
        'cust_dest_all30d_eps_gt80': dep,
        'mule_role_other_30d_max': mule_other_30d_max,
        'mule_role_other_30d_eps': mule_other_30d_eps,
        'chain_mule_other_30d_max': chain_mule_30d_max,
        'chain_mule_other_30d_eps': chain_mule_30d_eps,
    }


def _compute_collision_competitor(df_full: pd.DataFrame, links: pd.DataFrame, p_vec: np.ndarray) -> np.ndarray:
    n = len(df_full)
    steps = df_full['step'].values.astype(np.int64)
    amts = df_full['amount'].values.astype(np.float64)
    origs = df_full['nameOrig'].values.astype(np.int64)
    dests = df_full['nameDest'].values.astype(np.int64)
    t_arr = df_full['type'].values

    tr_mask = (t_arr == 'TRANSFER')
    co_tr_mask = (t_arr == 'TRANSFER') | (t_arr == 'CASH_OUT')

    tr_df = pd.DataFrame({
        'in_rid': np.flatnonzero(tr_mask), 'in_step': steps[tr_mask],
        'in_amt': amts[tr_mask], 'acct': dests[tr_mask], 'in_p': p_vec[tr_mask],
    })
    out_df = pd.DataFrame({
        'out_rid': np.flatnonzero(co_tr_mask), 'out_step': steps[co_tr_mask],
        'out_amt': amts[co_tr_mask], 'acct': origs[co_tr_mask],
    })
    cand = tr_df.merge(out_df, on='acct', how='inner')
    dt = cand['out_step'] - cand['in_step']
    rat = cand['out_amt'] / cand['in_amt']
    cand = cand[(dt >= 0) & (dt <= 48) & (rat >= 0.84) & (rat <= 1.005)]

    cand_s = cand.sort_values('in_p', ascending=False)
    top1 = cand_s.drop_duplicates('out_rid')
    top2 = cand_s.drop(index=top1.index).drop_duplicates('out_rid')

    t1_rid = pd.Series(top1['in_rid'].values, index=top1['out_rid'].values)
    t1_p = pd.Series(top1['in_p'].values, index=top1['out_rid'].values)
    t2_p = pd.Series(top2['in_p'].values, index=top2['out_rid'].values)

    comp_in = np.full(n, -1.0, dtype=np.float32)
    hn = links['hung_next_tx'].values
    v_idx = np.flatnonzero(hn >= 0)
    v_out = hn[v_idx]
    best_r = pd.Series(v_out).map(t1_rid).fillna(-1).values
    p1_v = pd.Series(v_out).map(t1_p).fillna(0.0).values
    p2_v = pd.Series(v_out).map(t2_p).fillna(0.0).values
    comp_in[v_idx] = np.where(best_r == v_idx, p2_v, p1_v).astype(np.float32)
    return comp_in


def build_s2_v5_features(
    df_full: pd.DataFrame, X5: pd.DataFrame, links: pd.DataFrame,
    p_dict_all: dict[str, np.ndarray], p1_cal: np.ndarray, p1_spw: np.ndarray,
    p1_nn: np.ndarray, p_solo_all: np.ndarray
) -> np.ndarray:
    n = len(df_full)
    m_names = sorted(p_dict_all.keys())
    P_mat = np.column_stack([p_dict_all[m] for m in m_names])
    L_mat = safe_logit(P_mat)

    hn = links['hung_next_tx'].values
    hp = links['hung_prev_tx'].values
    lf = links['link_fwd'].values
    lb = links['link_bwd'].values

    h_up_p1 = np.where(hp >= 0, p1_cal[np.maximum(hp, 0)], -1.0).astype(np.float32)
    h_dn_p1 = np.where(hn >= 0, p1_cal[np.maximum(hn, 0)], -1.0).astype(np.float32)
    b_up_p1 = np.where(lb >= 0, p1_cal[np.maximum(lb, 0)], -1.0).astype(np.float32)
    b_dn_p1 = np.where(lf >= 0, p1_cal[np.maximum(lf, 0)], -1.0).astype(np.float32)

    h_up_spw = np.where(hp >= 0, p1_spw[np.maximum(hp, 0)], -1.0).astype(np.float32)
    h_dn_spw = np.where(hn >= 0, p1_spw[np.maximum(hn, 0)], -1.0).astype(np.float32)
    h_up_nn = np.where(hp >= 0, p1_nn[np.maximum(hp, 0)], -1.0).astype(np.float32)
    h_dn_nn = np.where(hn >= 0, p1_nn[np.maximum(hn, 0)], -1.0).astype(np.float32)

    chain_max_p1 = p1_cal.astype(np.float32).copy()
    chain_root_p1 = p1_cal.astype(np.float32).copy()
    chain_sink_p1 = p1_cal.astype(np.float32).copy()
    cf = hn.copy()
    for _ in range(5):
        v = cf >= 0
        if not np.any(v):
            break
        vt = cf[v]
        chain_max_p1[v] = np.maximum(chain_max_p1[v], p1_cal[vt].astype(np.float32))
        chain_sink_p1[v] = p1_cal[vt].astype(np.float32)
        cf[v] = hn[vt]
    cb = hp.copy()
    for _ in range(5):
        v = cb >= 0
        if not np.any(v):
            break
        vs = cb[v]
        chain_max_p1[v] = np.maximum(chain_max_p1[v], p1_cal[vs].astype(np.float32))
        chain_root_p1[v] = p1_cal[vs].astype(np.float32)
        cb[v] = hp[vs]

    steps = df_full['step'].values.astype(np.int64)
    origs = df_full['nameOrig'].values.astype(np.int64)
    order_o = np.lexsort((steps, origs))
    inv_o = np.empty(n, dtype=np.int32)
    inv_o[order_o] = np.arange(n, dtype=np.int32)
    o_accts, o_steps = origs[order_o], steps[order_o]
    o_keys = o_accts * 10000 + o_steps
    p1_o = p1_cal[order_o]

    o_w1_sum, o_w1_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, p1_o, 1, 1)
    o_w3_sum, o_w3_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, p1_o, 3, 3)
    o_w6_sum, o_w6_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, p1_o, 6, 6)
    o_w24_sum, o_w24_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, p1_o, 24, 24)

    cust_30d = _customer_only_windows_and_30d(df_full, p1_cal, links)
    comp_in = _compute_collision_competitor(df_full, links, p1_cal)

    has_solo = p_solo_all > 0.0
    solo_prob_col = np.where(has_solo, p_solo_all, -1.0).astype(np.float32)
    solo_logit_col = np.where(has_solo, safe_logit(p_solo_all), -16.0).astype(np.float32)

    s2 = {}
    for i, m in enumerate(m_names):
        s2[f'p1_{m}'] = P_mat[:, i].astype(np.float32)
        s2[f'l1_{m}'] = L_mat[:, i].astype(np.float32)

    s2.update({
        'p1_cal': p1_cal.astype(np.float32),
        'l1_cal': safe_logit(p1_cal),
        'p1_spw': p1_spw.astype(np.float32),
        'l1_spw': safe_logit(p1_spw),
        'p1_nn': p1_nn.astype(np.float32),
        'l1_nn': safe_logit(p1_nn),
        'solo_spec_prob': solo_prob_col,
        'solo_spec_logit': solo_logit_col,
        'p1_std': P_mat.std(axis=1).astype(np.float32),
        'p1_range': (P_mat.max(axis=1) - P_mat.min(axis=1)).astype(np.float32),
        'l1_std': L_mat.std(axis=1).astype(np.float32),
        'h_up_p1': h_up_p1, 'h_dn_p1': h_dn_p1, 'b_up_p1': b_up_p1, 'b_dn_p1': b_dn_p1,
        'h_up_spw': h_up_spw, 'h_dn_spw': h_dn_spw, 'h_up_nn': h_up_nn, 'h_dn_nn': h_dn_nn,
        'h_up_logit': np.where(hp >= 0, safe_logit(np.maximum(h_up_p1, 0.0)), -16.0).astype(np.float32),
        'h_dn_logit': np.where(hn >= 0, safe_logit(np.maximum(h_dn_p1, 0.0)), -16.0).astype(np.float32),
        'chain_max_p1': chain_max_p1, 'chain_root_p1': chain_root_p1, 'chain_sink_p1': chain_sink_p1,
        'joint_pt_up_prod': np.where(h_up_p1 >= 0, p1_cal * h_up_p1, -1.0).astype(np.float32),
        'joint_pt_dn_prod': np.where(h_dn_p1 >= 0, p1_cal * h_dn_p1, -1.0).astype(np.float32),
        'comp_in_max_p1': comp_in,
        'dn_minus_comp_in_p1': np.where((h_dn_p1 >= 0) & (comp_in >= 0), h_dn_p1 - comp_in, 0.0).astype(np.float32),
        'o_w1_p1_sum': o_w1_sum[inv_o], 'o_w1_p1_max': o_w1_max[inv_o],
        'o_w3_p1_sum': o_w3_sum[inv_o], 'o_w3_p1_max': o_w3_max[inv_o],
        'o_w6_p1_sum': o_w6_sum[inv_o], 'o_w6_p1_max': o_w6_max[inv_o],
        'o_w24_p1_sum': o_w24_sum[inv_o], 'o_w24_p1_max': o_w24_max[inv_o],
    })
    s2.update(cust_30d)

    ctx_cols = [
        'amount', 'log_amt', 'is_micro_12', 'in_burst_deadzone_12_52', 'pay_dist_from_deadzone',
        'dist_sim_start', 'dist_sim_end', 'hour',
        'orig_n_total', 'dest_n_total', 'orig_is_ephem_le6', 'dest_is_ephem_le6', 'dest_is_sink1',
        'pair_undir_cnt', 'pair_undir_span', 'is_new_pair_24h', 'dt_nearest_pair',
        'orig_type_loyalty_loo', 'orig_mod_loyalty_loo', 'loyalty_broken_strict',
        'orig_clean_cash_agents', 'orig_cash_agent_conc',
        'amt_to_clean_med', 'amt_to_clean_mod_med', 'amt_to_clean_mod_max_loo',
        'amt_to_ot_loo_max', 'amt_to_cot_med', 'amt_to_cot_max_loo', 'log_amt_z_cot_loo',
        'orig_hour_circ_dist', 'orig_min_dist_clean_h', 'type_min_dist_clean_h',
        'hour_gap_log_pval', 'type_hour_gap_log_pval', 'clean_h_pm1_frac',
        'dest_w24_pt_cnt', 'orig_w24_pt_cnt', 'ato_solo_score', 'smooth_ato_logodds_proxy',
        'joint_personal_chisq', 'solo_loyal_agent_shock', 'co_interarrival_min',
        'cust_in_b24', 'cust_in_b72', 'amt_to_cust_in_b24', 'amt_to_cust_in_b72', 'cust_f24_replenish_ratio', 'h_since_cust_in_cap72',
        'mule_w24_max_in_acm', 'mule_w48_max_in_acm', 'mule_w48_max_in_otmax', 'mule_w48_max_in_hdist', 'mule_w48_comp_cnt',
        'pt_split_in', 'pt_split_out', 'pt_merge_in', 'pt_merge_out',
        'w0_orig_pay', 'w3_orig_m12', 'w6_orig_m12', 'pay_w4_min_amt', 'pay_w4_max_min_ratio',
        'w12_orig_ntr', 'w24_orig_nco', 'tr_cadence_w1_over_w12', 'w12_ntr_cv', 'w6_np_drain_to_clean_med',
        'hung_fwd_ratio', 'hung_fwd_dt', 'hung_fwd_bn', 'hung_bwd_ratio', 'hung_bwd_dt', 'hung_bwd_bn',
        'pt_competing_in_cnt', 'pt_competing_out_cnt', 'pt_out_is_structuring',
        'orig_split_flow_ratio_w12', 'dest_split_flow_ratio_w12',
        'orig_loeo_pure_mule_cnt', 'dest_loeo_pure_mule_cnt', 'orig_loeo_mule_eps', 'dest_loeo_mule_eps',
        'chain_loeo_max_mule_eps', 'is_1hop_clean_dest_past_victim', 'chain_total_hops',
        'up_amt_cm_med', 'up_w12_ntr', 'up_min_hdist', 'dn_is_new_pair', 'dn_loy_broken',
    ]
    for c in ctx_cols:
        s2[c] = X5[c].values.astype(np.float32)

    return pd.DataFrame(s2).to_numpy().astype(np.float32)


def build_round2_s3_v5(S2_base: np.ndarray, df_full: pd.DataFrame, links: pd.DataFrame, p2_cons: np.ndarray) -> np.ndarray:
    hn = links['hung_next_tx'].values
    hp = links['hung_prev_tx'].values
    s2_up = np.where(hp >= 0, p2_cons[np.maximum(hp, 0)], -1.0).astype(np.float32)
    s2_dn = np.where(hn >= 0, p2_cons[np.maximum(hn, 0)], -1.0).astype(np.float32)

    s2_chain_max = p2_cons.astype(np.float32).copy()
    cf = hn.copy()
    for _ in range(5):
        v = cf >= 0
        if not np.any(v):
            break
        vt = cf[v]
        s2_chain_max[v] = np.maximum(s2_chain_max[v], p2_cons[vt].astype(np.float32))
        cf[v] = hn[vt]
    cb = hp.copy()
    for _ in range(5):
        v = cb >= 0
        if not np.any(v):
            break
        vs = cb[v]
        s2_chain_max[v] = np.maximum(s2_chain_max[v], p2_cons[vs].astype(np.float32))
        cb[v] = hp[vs]

    cust2 = _customer_only_windows_and_30d(df_full, p2_cons, links)
    comp2 = _compute_collision_competitor(df_full, links, p2_cons)

    r2_mat = np.column_stack([
        p2_cons.astype(np.float32),
        safe_logit(p2_cons),
        s2_up, s2_dn,
        np.where(hp >= 0, safe_logit(np.maximum(s2_up, 0.0)), -16.0).astype(np.float32),
        np.where(hn >= 0, safe_logit(np.maximum(s2_dn, 0.0)), -16.0).astype(np.float32),
        s2_chain_max,
        comp2,
        cust2['cust_orig_w24_max'], cust2['cust_orig_w96_max'], cust2['cust_orig_all30d_max'], cust2['cust_orig_all30d_eps_gt80'],
        cust2['cust_dest_w24_max'], cust2['cust_dest_w96_max'], cust2['cust_dest_all30d_max'], cust2['cust_dest_all30d_eps_gt80'],
        cust2['mule_role_other_30d_max'], cust2['chain_mule_other_30d_max'],
    ])
    return np.hstack([S2_base, r2_mat])


class MetaResMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 192, dropout: float = 0.25):
        super().__init__()
        self.skip = nn.Linear(in_dim, 1)
        self.in_l = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout))
        self.b1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout))
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.in_l(x)
        h = h + self.b1(h)
        return (self.head(h) + 0.35 * self.skip(x)).squeeze(-1)


def train_meta_nn_gpu(X_tr, y_tr, X_va, y_va, X_te, device, epochs: int, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=1e5, neginf=-1e5)
    X_te = np.nan_to_num(X_te, nan=0.0, posinf=1e5, neginf=-1e5)

    qt = QuantileTransformer(n_quantiles=1000, output_distribution='normal', subsample=80000, random_state=seed)
    Xtr_q = np.clip(qt.fit_transform(X_tr), -5.0, 5.0).astype(np.float32)
    Xte_q = np.clip(qt.transform(X_te), -5.0, 5.0).astype(np.float32)

    Xsl_tr = np.sign(X_tr) * np.log1p(np.abs(X_tr))
    mu = Xsl_tr.mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(Xsl_tr.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
    Xtr_s = np.hstack([Xtr_q, np.clip((Xsl_tr - mu) / sd, -7.0, 7.0).astype(np.float32)])
    Xte_s = np.hstack([Xte_q, np.clip((np.sign(X_te) * np.log1p(np.abs(X_te)) - mu) / sd, -7.0, 7.0).astype(np.float32)])

    xg_tr = torch.from_numpy(Xtr_s).to(device)
    yg_tr = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    xg_te = torch.from_numpy(Xte_s).to(device)

    if X_va is not None:
        X_va = np.nan_to_num(X_va, nan=0.0, posinf=1e5, neginf=-1e5)
        Xva_q = np.clip(qt.transform(X_va), -5.0, 5.0).astype(np.float32)
        Xva_s = np.hstack([Xva_q, np.clip((np.sign(X_va) * np.log1p(np.abs(X_va)) - mu) / sd, -7.0, 7.0).astype(np.float32)])
        xg_va = torch.from_numpy(Xva_s).to(device)
        yg_va = torch.from_numpy(y_va.astype(np.float32)).to(device)
    else:
        xg_va, yg_va = None, None

    model = MetaResMLP(Xtr_s.shape[1], hidden=192, dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=8e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-5)
    crit = nn.BCEWithLogitsLoss()

    n_s = len(Xtr_s)
    bs = 1024
    snaps = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_s, device=device)
        for s in range(0, n_s, bs):
            idx = perm[s:s + bs]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xg_tr[idx]), yg_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            if xg_va is not None:
                va_l = torch.cat([model(xg_va[k:k + 32768]) for k in range(0, len(xg_va), 32768)])
                vl = crit(va_l, yg_va).item()
                if len(snaps) < 3 or vl < snaps[-1][0]:
                    te_l = torch.cat([model(xg_te[k:k + 32768]) for k in range(0, len(xg_te), 32768)])
                    snaps.append((vl, torch.sigmoid(va_l).cpu().numpy(), torch.sigmoid(te_l).cpu().numpy(), ep + 1))
                    snaps.sort(key=lambda x: x[0])
                    snaps = snaps[:3]
            elif ep >= epochs - 3:
                te_l = torch.cat([model(xg_te[k:k + 32768]) for k in range(0, len(xg_te), 32768)])
                snaps.append((0.0, None, torch.sigmoid(te_l).cpu().numpy(), ep + 1))

    te_p = np.mean([s[2] for s in snaps], axis=0)
    va_p = np.mean([s[1] for s in snaps], axis=0) if xg_va is not None else None
    bep = snaps[0][3] if xg_va is not None else epochs
    del xg_tr, yg_tr, xg_te, xg_va, yg_va, model
    torch.cuda.empty_cache()
    return va_p, te_p, bep


def main():
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    n_tr, n_te = len(train_pd), len(test_pd)
    full_pd = pd.concat([
        train_pd[['step', 'type', 'amount', 'nameOrig', 'nameDest']],
        test_pd[['step', 'type', 'amount', 'nameOrig', 'nameDest']]
    ], ignore_index=True)

    X5 = pl.read_parquet(f"{DATA_DIR}/features_v5_champ.parquet").to_pandas()
    links = pl.read_parquet(f"{DATA_DIR}/graph_links_v4.parquet").to_pandas()
    folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
    cand_tr = train_pd['type'].isin(CANDIDATE_TYPES).values
    cand_te = test_pd['type'].isin(CANDIDATE_TYPES).values
    y_tr = train_pd['isFraud'].values

    # Load ALL 25 Strictly-OOF Stage-1 Models (v5 + v4 + v3 + v2)!
    s1_names = [
        'lgb_v5_spec', 'lgb_v5_uni', 'xgb_v5_spec', 'cat_v5_spec', 'nn_v5_cal',
        'lgb_v4_uni', 'lgb_v4_spec', 'lgb_v4_spw',
        'cat_v4_uni', 'cat_v4_spec', 'cat_v4_spw',
        'xgb_v4_uni', 'xgb_v4_spec', 'nn_v4_cal', 'nn_v4_spw',
        'lgb_v3_uni', 'lgb_v3_spec', 'lgb_v3_spw',
        'cat_v3_uni', 'cat_v3_spec', 'cat_v3_spw',
        'lgb_v2_spec', 'cat_v2_spec', 'xgb_v2_spec', 'nn_v2',
    ]
    oof_s1, test_s1, p_dict_all = {}, {}, {}
    print("=== LOADING 25 PURE STAGE-1 MODELS (v5 + v4 + v3 + v2) ===", flush=True)
    for m in s1_names:
        o = np.load(f"{OUT_DIR}/oof_{m}.npy")
        t = np.load(f"{OUT_DIR}/test_{m}.npy")
        o[~cand_tr] = 0.0
        t[~cand_te] = 0.0
        oof_s1[m], test_s1[m] = o, t
        p_dict_all[m] = np.concatenate([o, t])
        f4 = folds == 4
        print(f"  {m:13s}: PR={average_precision_score(y_tr, o):.8f} | ROC={roc_auc_score(y_tr, o):.10f} || F4 ROC={roc_auc_score(y_tr[f4], o[f4]):.10f}", flush=True)

    oof_solo = np.load(f"{OUT_DIR}/oof_v5_solo_spec.npy")
    te_solo = np.load(f"{OUT_DIR}/test_v5_solo_spec.npy")
    p_solo_all = np.concatenate([oof_solo, te_solo])

    # Fit Strictly OOF Per-Type Stage-1 Consensus (`p1_cal`), SPW Consensus (`p1_spw`), and NN Consensus (`p1_nn`)!
    cal_keys = [
        'lgb_v5_spec', 'lgb_v5_uni', 'xgb_v5_spec', 'cat_v5_spec', 'nn_v5_cal',
        'lgb_v4_uni', 'cat_v4_spec', 'cat_v4_uni', 'xgb_v4_spec', 'nn_v4_cal',
        'cat_v3_spec', 'lgb_v3_spec', 'xgb_v2_spec', 'nn_v2',
    ]
    O_cal = np.column_stack([oof_s1[k] for k in cal_keys])
    T_cal = np.column_stack([test_s1[k] for k in cal_keys])
    LO_cal, LT_cal = safe_logit(O_cal), safe_logit(T_cal)

    oof_p1_cal = np.zeros(n_tr, dtype=np.float64)
    te_p1_cal = np.zeros(n_te, dtype=np.float64)
    for t_name in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
        t_tr_m = (train_pd['type'].values == t_name)
        t_te_m = (test_pd['type'].values == t_name)
        for f in range(N_FOLDS):
            tr_c, va_c = (folds != f) & t_tr_m, (folds == f) & t_tr_m
            yt, Om, LOm = y_tr[tr_c], O_cal[tr_c], LO_cal[tr_c]

            def obj(v):
                w = np.maximum(v[:-1], 0.0)
                s = np.sum(w)
                if s <= 1e-12:
                    return 1e9
                w /= s
                a = np.clip(v[-1], 0.0, 1.0)
                p = np.clip(a * (Om @ w) + (1.0 - a) * expit(LOm @ w), 1e-7, 1.0 - 1e-7)
                return 10000.0 * log_loss(yt, p) + 0.35 * np.sum((w - 1.0 / len(w)) ** 2)

            v0 = np.append(np.ones(len(cal_keys)) / len(cal_keys), 0.70)
            res = minimize(obj, v0, method='L-BFGS-B', bounds=[(0.0, 1.0)] * len(v0), options={'ftol': 1e-12, 'maxiter': 300})
            w = np.maximum(res.x[:-1], 0.0)
            w /= np.sum(w)
            a = np.clip(res.x[-1], 0.0, 1.0)
            oof_p1_cal[va_c] = a * (O_cal[va_c] @ w) + (1.0 - a) * expit(LO_cal[va_c] @ w)
            te_p1_cal[t_te_m] += (a * (T_cal[t_te_m] @ w) + (1.0 - a) * expit(LT_cal[t_te_m] @ w)) / N_FOLDS

    oof_p1_spw = 0.28 * oof_s1['cat_v4_spw'] + 0.25 * oof_s1['lgb_v4_spw'] + 0.20 * oof_s1['nn_v4_spw'] + 0.15 * oof_s1['cat_v3_spw'] + 0.12 * oof_s1['lgb_v3_spw']
    te_p1_spw = 0.28 * test_s1['cat_v4_spw'] + 0.25 * test_s1['lgb_v4_spw'] + 0.20 * test_s1['nn_v4_spw'] + 0.15 * test_s1['cat_v3_spw'] + 0.12 * test_s1['lgb_v3_spw']
    oof_p1_nn = 0.45 * oof_s1['nn_v5_cal'] + 0.30 * oof_s1['nn_v4_cal'] + 0.15 * oof_s1['nn_v4_spw'] + 0.10 * oof_s1['nn_v2']
    te_p1_nn = 0.45 * test_s1['nn_v5_cal'] + 0.30 * test_s1['nn_v4_cal'] + 0.15 * test_s1['nn_v4_spw'] + 0.10 * test_s1['nn_v2']

    evaluate_predictions(train_pd, oof_p1_cal, folds, label="v5 Stage-1 Consensus (25 Models)")

    # Build Customer-Only 30-Day Transductive Belief Base Matrix!
    print("\nBuilding v5 Customer-Only 30-Day Transductive Stage-2 Matrix...", flush=True)
    S2_base = build_s2_v5_features(
        full_pd, X5, links, p_dict_all,
        np.concatenate([oof_p1_cal, te_p1_cal]),
        np.concatenate([oof_p1_spw, te_p1_spw]),
        np.concatenate([oof_p1_nn, te_p1_nn]),
        p_solo_all,
    )

    full_o = full_pd['nameOrig'].values.astype(np.int64)
    full_d = full_pd['nameDest'].values.astype(np.int64)
    full_s = full_pd['step'].values.astype(np.int64)
    t_ids = X5['type_id'].values.astype(np.int8)
    is_np = X5['is_new_pair_24h'].values.astype(np.int32)

    fold_rep = {
        f: compute_nested_reputation_v4(full_o, full_d, full_s, t_ids, is_np, links, y_tr, folds, outer_val_fold=f)
        for f in range(N_FOLDS)
    }
    full_rep = compute_nested_reputation_v4(full_o, full_d, full_s, t_ids, is_np, links, y_tr, folds, outer_val_fold=None)

    def get_M(base_mat, rep_m, mask_b, is_test=False):
        if not is_test:
            return np.hstack([base_mat[:n_tr][mask_b], rep_m[:n_tr][mask_b]])
        else:
            return np.hstack([base_mat[n_tr:][mask_b], rep_m[n_tr:][mask_b]])

    # =========================================================================
    # PER-TYPE STAGE-2 (ROUND 1): Separate Specialists for PAYMENT, TRANSFER, CASH_OUT!
    # =========================================================================
    lgb_cfg = {'PAYMENT': (15, 30), 'TRANSFER': (31, 25), 'CASH_OUT': (31, 20)}
    cat_cfg = {'PAYMENT': (5, 8.0), 'TRANSFER': (6, 8.0), 'CASH_OUT': (6, 8.0)}
    xgb_cfg = {'PAYMENT': (4, 5.0), 'TRANSFER': (5, 5.0), 'CASH_OUT': (5, 4.0)}

    s2_keys = ['s2_v5_pt_lgb', 's2_v5_pt_cat', 's2_v5_pt_xgb', 's2_v5_pt_nn']
    if all(os.path.exists(f"{OUT_DIR}/oof_{nm}.npy") and os.path.exists(f"{OUT_DIR}/test_{nm}.npy") for nm in s2_keys):
        print("\nSkipping Stage-2 Per-Type (all 4 models already saved); loading from disk...", flush=True)
        oof_s2_lgb, te_s2_lgb = np.load(f"{OUT_DIR}/oof_s2_v5_pt_lgb.npy"), np.load(f"{OUT_DIR}/test_s2_v5_pt_lgb.npy")
        oof_s2_cat, te_s2_cat = np.load(f"{OUT_DIR}/oof_s2_v5_pt_cat.npy"), np.load(f"{OUT_DIR}/test_s2_v5_pt_cat.npy")
        oof_s2_xgb, te_s2_xgb = np.load(f"{OUT_DIR}/oof_s2_v5_pt_xgb.npy"), np.load(f"{OUT_DIR}/test_s2_v5_pt_xgb.npy")
        oof_s2_nn, te_s2_nn = np.load(f"{OUT_DIR}/oof_s2_v5_pt_nn.npy"), np.load(f"{OUT_DIR}/test_s2_v5_pt_nn.npy")
    else:
        print("\n--- Training Dedicated PER-TYPE Stage-2 Meta-Specialists (LGB, GPU CatBoost, XGB, GPU ResMLP) ---", flush=True)
        oof_s2_lgb, te_s2_lgb = np.zeros(n_tr), np.zeros(n_te)
        oof_s2_cat, te_s2_cat = np.zeros(n_tr), np.zeros(n_te)
        oof_s2_xgb, te_s2_xgb = np.zeros(n_tr), np.zeros(n_te)
        oof_s2_nn, te_s2_nn = np.zeros(n_tr), np.zeros(n_te)

        for t_name in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
            t_tr_m = (train_pd['type'].values == t_name)
            t_te_m = (test_pd['type'].values == t_name)

            nl, mcs = lgb_cfg[t_name]
            p_lgb = {
                'objective': 'binary', 'metric': 'binary_logloss', 'learning_rate': 0.02,
                'num_leaves': nl, 'max_depth': 6, 'min_child_samples': mcs,
                'subsample': 0.85, 'subsample_freq': 1, 'colsample_bytree': 0.72,
                'reg_alpha': 1.5, 'reg_lambda': 6.0, 'n_jobs': 8, 'random_state': 6100, 'verbose': -1,
            }
            cdv, cl2 = cat_cfg[t_name]
            xdp, xmcw = xgb_cfg[t_name]
            p_xgb = {
                'objective': 'binary:logistic', 'eval_metric': 'logloss', 'tree_method': 'hist',
                'nthread': 8, 'learning_rate': 0.022, 'max_depth': xdp, 'min_child_weight': xmcw,
                'subsample': 0.85, 'colsample_bytree': 0.72, 'reg_alpha': 1.5, 'reg_lambda': 6.0, 'seed': 6300,
            }

            te_l_cv, te_c_cv, te_x_cv, te_n_cv = np.zeros(t_te_m.sum()), np.zeros(t_te_m.sum()), np.zeros(t_te_m.sum()), np.zeros(t_te_m.sum())
            it_l, it_c, it_x, ep_n = [], [], [], []

            for f in range(N_FOLDS):
                tr_m, va_m = (folds != f) & t_tr_m, (folds == f) & t_tr_m
                Xtr = get_M(S2_base, fold_rep[f], tr_m, False)
                Xva = get_M(S2_base, fold_rep[f], va_m, False)
                Xte = get_M(S2_base, fold_rep[f], t_te_m, True)
                yt, yv = y_tr[tr_m], y_tr[va_m]

                # LGB
                dl, dv = lgb.Dataset(Xtr, label=yt), lgb.Dataset(Xva, label=yv)
                bl = lgb.train(p_lgb, dl, num_boost_round=1500, valid_sets=[dv], callbacks=[lgb.early_stopping(80, verbose=False)])
                it_l.append(bl.best_iteration)
                oof_s2_lgb[va_m] = bl.predict(Xva, num_iteration=bl.best_iteration)
                te_l_cv += bl.predict(Xte, num_iteration=bl.best_iteration) / N_FOLDS

                # CatBoost GPU
                cb = CatBoostClassifier(iterations=1800, learning_rate=0.03, depth=cdv, l2_leaf_reg=cl2,
                                        loss_function='Logloss', eval_metric='Logloss', task_type='GPU', random_seed=6200 + f, verbose=False)
                cb.fit(Xtr, yt, eval_set=(Xva, yv), early_stopping_rounds=100, verbose=False)
                it_c.append(cb.get_best_iteration())
                oof_s2_cat[va_m] = cb.predict_proba(Xva)[:, 1]
                te_c_cv += cb.predict_proba(Xte)[:, 1] / N_FOLDS

                # XGBoost
                dx_tr, dx_va, dx_te = xgb.DMatrix(Xtr, label=yt), xgb.DMatrix(Xva, label=yv), xgb.DMatrix(Xte)
                bx = xgb.train(p_xgb, dx_tr, num_boost_round=1500, evals=[(dx_va, 'val')], early_stopping_rounds=80, verbose_eval=False)
                it_x.append(bx.best_iteration + 1)
                oof_s2_xgb[va_m] = bx.predict(dx_va, iteration_range=(0, bx.best_iteration + 1))
                te_x_cv += bx.predict(dx_te, iteration_range=(0, bx.best_iteration + 1)) / N_FOLDS

                # GPU ResMLP
                vp, tp, bep = train_meta_nn_gpu(Xtr, yt, Xva, yv, Xte, device, epochs=16, seed=6400 + f)
                oof_s2_nn[va_m] = vp
                te_n_cv += tp / N_FOLDS
                ep_n.append(bep)

            # Full-Train 2-Seed Retraining (`50/50`)
            Xft_tr = get_M(S2_base, full_rep, t_tr_m, False)
            Xft_te = get_M(S2_base, full_rep, t_te_m, True)
            dx_ft_tr, dx_ft_te = xgb.DMatrix(Xft_tr, label=y_tr[t_tr_m]), xgb.DMatrix(Xft_te)
            te_l_ft, te_c_ft, te_x_ft, te_n_ft = np.zeros_like(te_l_cv), np.zeros_like(te_l_cv), np.zeros_like(te_l_cv), np.zeros_like(te_l_cv)

            for sd in [6501, 6502]:
                blf = lgb.train({**p_lgb, 'random_state': sd}, lgb.Dataset(Xft_tr, label=y_tr[t_tr_m]), num_boost_round=max(int(np.mean(it_l) * 1.12), 120))
                te_l_ft += blf.predict(Xft_te) / 2.0

                cbf = CatBoostClassifier(iterations=max(int(np.mean(it_c) * 1.12), 200), learning_rate=0.03, depth=cdv, l2_leaf_reg=cl2,
                                         loss_function='Logloss', task_type='GPU', random_seed=sd, verbose=False)
                cbf.fit(Xft_tr, y_tr[t_tr_m], verbose=False)
                te_c_ft += cbf.predict_proba(Xft_te)[:, 1] / 2.0

                bxf = xgb.train({**p_xgb, 'seed': sd}, dx_ft_tr, num_boost_round=max(int(np.mean(it_x) * 1.12), 120))
                te_x_ft += bxf.predict(dx_ft_te) / 2.0

                _, tpn, _ = train_meta_nn_gpu(Xft_tr, y_tr[t_tr_m], None, None, Xft_te, device, epochs=max(int(np.round(np.mean(ep_n))) + 1, 12), seed=sd)
                te_n_ft += tpn / 2.0

            te_s2_lgb[t_te_m] = 0.5 * te_l_cv + 0.5 * te_l_ft
            te_s2_cat[t_te_m] = 0.5 * te_c_cv + 0.5 * te_c_ft
            te_s2_xgb[t_te_m] = 0.5 * te_x_cv + 0.5 * te_x_ft
            te_s2_nn[t_te_m] = 0.5 * te_n_cv + 0.5 * te_n_ft

            print(f"  S2 Per-Type {t_name:8s}: LGB(PR={average_precision_score(y_tr[t_tr_m], oof_s2_lgb[t_tr_m]):.6f}, ROC={roc_auc_score(y_tr[t_tr_m], oof_s2_lgb[t_tr_m]):.8f}) | "
                  f"CAT(PR={average_precision_score(y_tr[t_tr_m], oof_s2_cat[t_tr_m]):.6f}, ROC={roc_auc_score(y_tr[t_tr_m], oof_s2_cat[t_tr_m]):.8f}) | "
                  f"XGB(PR={average_precision_score(y_tr[t_tr_m], oof_s2_xgb[t_tr_m]):.6f}) | "
                  f"NN(ROC={roc_auc_score(y_tr[t_tr_m], oof_s2_nn[t_tr_m]):.8f})", flush=True)

        for nm, oo, tt in [
            ('s2_v5_pt_lgb', oof_s2_lgb, te_s2_lgb),
            ('s2_v5_pt_cat', oof_s2_cat, te_s2_cat),
            ('s2_v5_pt_xgb', oof_s2_xgb, te_s2_xgb),
            ('s2_v5_pt_nn',  oof_s2_nn,  te_s2_nn),
        ]:
            print(f"  GLOBAL {nm:13s}: PR={average_precision_score(y_tr, oo):.8f} | ROC={roc_auc_score(y_tr, oo):.10f}", flush=True)
            np.save(f"{OUT_DIR}/oof_{nm}.npy", oo)
            np.save(f"{OUT_DIR}/test_{nm}.npy", tt)

    # =========================================================================
    # PER-TYPE STAGE-3 (ROUND 2): Iterative Customer-Only 30-Day + Chain Belief!
    # =========================================================================
    if os.path.exists(f"{OUT_DIR}/oof_s3_v5_pt_lgb.npy") and os.path.exists(f"{OUT_DIR}/test_s3_v5_pt_lgb.npy") and \
       os.path.exists(f"{OUT_DIR}/oof_s3_v5_pt_cat.npy") and os.path.exists(f"{OUT_DIR}/test_s3_v5_pt_cat.npy"):
        print("\nSkipping Stage-3 Per-Type (already saved).", flush=True)
        return
    print("\nRunning v5 PER-TYPE Stage-3 (Round-2 Iterative Customer-Only 30-Day Belief)...", flush=True)
    oof_p2_pt = 0.35 * oof_s2_lgb + 0.35 * oof_s2_cat + 0.20 * oof_s2_xgb + 0.10 * oof_s2_nn
    te_p2_pt = 0.35 * te_s2_lgb + 0.35 * te_s2_cat + 0.20 * te_s2_xgb + 0.10 * te_s2_nn
    S3_base = build_round2_s3_v5(S2_base, full_pd, links, np.concatenate([oof_p2_pt, te_p2_pt]))

    oof_s3_lgb, te_s3_lgb = np.zeros(n_tr), np.zeros(n_te)
    oof_s3_cat, te_s3_cat = np.zeros(n_tr), np.zeros(n_te)

    for t_name in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
        t_tr_m = (train_pd['type'].values == t_name)
        t_te_m = (test_pd['type'].values == t_name)
        nl, mcs = lgb_cfg[t_name]
        p_lgb3 = {
            'objective': 'binary', 'metric': 'binary_logloss', 'learning_rate': 0.02,
            'num_leaves': nl, 'max_depth': 6, 'min_child_samples': mcs,
            'subsample': 0.85, 'subsample_freq': 1, 'colsample_bytree': 0.72,
            'reg_alpha': 1.8, 'reg_lambda': 7.5, 'n_jobs': 8, 'random_state': 7100, 'verbose': -1,
        }
        cdv, _ = cat_cfg[t_name]
        te_l_cv, te_c_cv = np.zeros(t_te_m.sum()), np.zeros(t_te_m.sum())
        it_l, it_c = [], []

        for f in range(N_FOLDS):
            tr_m, va_m = (folds != f) & t_tr_m, (folds == f) & t_tr_m
            Xtr = get_M(S3_base, fold_rep[f], tr_m, False)
            Xva = get_M(S3_base, fold_rep[f], va_m, False)
            Xte = get_M(S3_base, fold_rep[f], t_te_m, True)
            yt, yv = y_tr[tr_m], y_tr[va_m]

            dl, dv = lgb.Dataset(Xtr, label=yt), lgb.Dataset(Xva, label=yv)
            bl = lgb.train(p_lgb3, dl, num_boost_round=1200, valid_sets=[dv], callbacks=[lgb.early_stopping(80, verbose=False)])
            it_l.append(bl.best_iteration)
            oof_s3_lgb[va_m] = bl.predict(Xva, num_iteration=bl.best_iteration)
            te_l_cv += bl.predict(Xte, num_iteration=bl.best_iteration) / N_FOLDS

            cb = CatBoostClassifier(iterations=1600, learning_rate=0.03, depth=cdv, l2_leaf_reg=10.0,
                                    loss_function='Logloss', eval_metric='Logloss', task_type='GPU', random_seed=7200 + f, verbose=False)
            cb.fit(Xtr, yt, eval_set=(Xva, yv), early_stopping_rounds=100, verbose=False)
            it_c.append(cb.get_best_iteration())
            oof_s3_cat[va_m] = cb.predict_proba(Xva)[:, 1]
            te_c_cv += cb.predict_proba(Xte)[:, 1] / N_FOLDS

        Xft_tr = get_M(S3_base, full_rep, t_tr_m, False)
        Xft_te = get_M(S3_base, full_rep, t_te_m, True)
        te_l_ft, te_c_ft = np.zeros_like(te_l_cv), np.zeros_like(te_l_cv)
        for sd in [7501, 7502]:
            blf = lgb.train({**p_lgb3, 'random_state': sd}, lgb.Dataset(Xft_tr, label=y_tr[t_tr_m]), num_boost_round=max(int(np.mean(it_l) * 1.12), 120))
            te_l_ft += blf.predict(Xft_te) / 2.0

            cbf = CatBoostClassifier(iterations=max(int(np.mean(it_c) * 1.12), 200), learning_rate=0.03, depth=cdv, l2_leaf_reg=10.0,
                                     loss_function='Logloss', task_type='GPU', random_seed=sd, verbose=False)
            cbf.fit(Xft_tr, y_tr[t_tr_m], verbose=False)
            te_c_ft += cbf.predict_proba(Xft_te)[:, 1] / 2.0

        te_s3_lgb[t_te_m] = 0.5 * te_l_cv + 0.5 * te_l_ft
        te_s3_cat[t_te_m] = 0.5 * te_c_cv + 0.5 * te_c_ft

    for nm, oo, tt in [('s3_v5_pt_lgb', oof_s3_lgb, te_s3_lgb), ('s3_v5_pt_cat', oof_s3_cat, te_s3_cat)]:
        print(f"  GLOBAL {nm:13s}: PR={average_precision_score(y_tr, oo):.8f} | ROC={roc_auc_score(y_tr, oo):.10f}", flush=True)
        np.save(f"{OUT_DIR}/oof_{nm}.npy", oo)
        np.save(f"{OUT_DIR}/test_{nm}.npy", tt)

    print(f"Completed all v5 Per-Type S2/S3 Specialists in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
