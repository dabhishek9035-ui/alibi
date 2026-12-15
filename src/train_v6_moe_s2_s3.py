import os
import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
import xgboost as xgb
import torch
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import logit, expit
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from validation import assign_time_folds, evaluate_predictions, CANDIDATE_TYPES, N_FOLDS
from reputation_v6 import compute_nested_reputation_v6
from train_v5_pertype_s2_s3 import safe_logit, _window_sum_and_loo_max, train_meta_nn_gpu

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"


def _compute_collision_competitor_links(
    df_full: pd.DataFrame, hn: np.ndarray, p_vec: np.ndarray, min_ratio: float = 0.895, max_dt: int = 36
) -> np.ndarray:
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
    rat = cand['out_amt'] / np.maximum(cand['in_amt'], 1e-6)
    cand = cand[(dt >= 0) & (dt <= max_dt) & (rat >= min_ratio) & (rat <= 1.005)]

    cand_s = cand.sort_values('in_p', ascending=False)
    top1 = cand_s.drop_duplicates('out_rid')
    top2 = cand_s.drop(index=top1.index).drop_duplicates('out_rid')

    t1_rid = pd.Series(top1['in_rid'].values, index=top1['out_rid'].values)
    t1_p = pd.Series(top1['in_p'].values, index=top1['out_rid'].values)
    t2_p = pd.Series(top2['in_p'].values, index=top2['out_rid'].values)

    comp_in = np.full(n, -1.0, dtype=np.float32)
    v_idx = np.flatnonzero(hn >= 0)
    if len(v_idx) > 0:
        v_out = hn[v_idx]
        best_r = pd.Series(v_out).map(t1_rid).fillna(-1).values
        p1_v = pd.Series(v_out).map(t1_p).fillna(0.0).values
        p2_v = pd.Series(v_out).map(t2_p).fillna(0.0).values
        comp_in[v_idx] = np.where(best_r == v_idx, p2_v, p1_v).astype(np.float32)
    return comp_in


def _customer_only_purity_30d(
    df_full: pd.DataFrame, p_vec: np.ndarray, links6: pd.DataFrame
) -> dict[str, np.ndarray]:
    """
    Customer-only (TRANSFER|CASH_OUT on nameOrig, TRANSFER on nameDest) 30d window features
    + fraud-vs-clean purity ratios + 2-hop graph propagation across hung6 (`both_eff_new == 1`) & split/merge!
    Excludes self + all 1-hop hung6/hung4/split/merge partner row indices.
    """
    n = len(df_full)
    t_arr = df_full['type'].values
    steps = df_full['step'].values.astype(np.int64)
    origs = df_full['nameOrig'].values.astype(np.int64)
    dests = df_full['nameDest'].values.astype(np.int64)

    hp6 = links6['hung6_prev_tx'].values
    hn6 = links6['hung6_next_tx'].values
    hp4 = links6['hung_prev_tx'].values
    hn4 = links6['hung_next_tx'].values
    sp1 = links6['split_p1'].values
    sp2 = links6['split_p2'].values
    mg1 = links6['merge_p1'].values
    mg2 = links6['merge_p2'].values

    is_tc_all = (t_arr == 'TRANSFER') | (t_arr == 'CASH_OUT')
    is_tr_all = (t_arr == 'TRANSFER')

    # Total customer-side event counts per account (including low-p events -> denominator for purity!)
    cust_ev_accts = np.concatenate([origs[is_tc_all], dests[is_tr_all]]).astype(np.int64)
    cust_ev_rids = np.concatenate([np.flatnonzero(is_tc_all), np.flatnonzero(is_tr_all)]).astype(np.int32)
    cust_tot_s = pd.DataFrame({'a': cust_ev_accts, 'r': cust_ev_rids}).drop_duplicates(['a', 'r']).groupby('a').size()
    orig_cust_tot = pd.Series(origs).map(cust_tot_s).fillna(0.0).values.astype(np.float32)
    dest_cust_tot = pd.Series(dests).map(cust_tot_s).fillna(0.0).values.astype(np.float32)

    m_tc = is_tc_all & (p_vec > 0.002)
    m_tr = is_tr_all & (p_vec > 0.002)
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

    hi_m = ep > 0.80
    ea_h, es_h, er_h = ea[hi_m], es[hi_m], er[hi_m]
    ek_h = ea_h * 10000 + es_h

    def query_cust_side(q_accts: np.ndarray, q_active: np.ndarray, cust_tot_arr: np.ndarray):
        def _init():
            return np.full(n, -1.0 if not np.all(q_active) else 0.0, dtype=np.float32)

        w24_mx, w96_mx, all_mx, all_top2, all_sum20, all_eps80 = _init(), _init(), _init(), _init(), _init(), _init()
        q_idx = np.flatnonzero(q_active)
        qa = q_accts[q_idx]
        qs = steps[q_idx]

        L_all = np.searchsorted(ekeys, qa * 10000 - 1, side='right')
        R_all = np.searchsorted(ekeys, qa * 10000 + 9999, side='right')
        for pos in np.flatnonzero(R_all > L_all):
            i = q_idx[pos]
            si = qs[pos]
            excl = {i, hp6[i], hn6[i], hp4[i], hn4[i], sp1[i], sp2[i], mg1[i], mg2[i]}
            m24 = m96 = m1 = m2 = s20 = 0.0
            for k in range(L_all[pos], R_all[pos]):
                rk = int(er[k])
                if rk in excl:
                    continue
                vk = float(ep[k])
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
            w24_mx[i], w96_mx[i], all_mx[i], all_top2[i], all_sum20[i] = m24, m96, m1, m2, s20

        Lh = np.searchsorted(ek_h, qa * 10000 - 1, side='right')
        Rh = np.searchsorted(ek_h, qa * 10000 + 9999, side='right')
        for pos in np.flatnonzero(Rh > Lh):
            i = q_idx[pos]
            si = int(qs[pos])
            excl = {i, hp6[i], hn6[i], hp4[i], hn4[i], sp1[i], sp2[i], mg1[i], mg2[i]}
            ep_cnt = 0
            last_s = -9999
            for k in range(Lh[pos], Rh[pos]):
                rk = int(er_h[k])
                if rk in excl:
                    continue
                sk = int(es_h[k])
                if abs(sk - si) <= 30:
                    continue
                if sk - last_s > 36:
                    ep_cnt += 1
                last_s = sk
            all_eps80[i] = float(ep_cnt)

        if not np.all(q_active):
            for arr in (w24_mx, w96_mx, all_mx, all_top2, all_sum20, all_eps80):
                arr[q_active & (arr < 0)] = 0.0

        purity = np.where(q_active, np.maximum(all_sum20, 0.0) / (cust_tot_arr + 2.0), -1.0).astype(np.float32)
        return w24_mx, w96_mx, all_mx, all_top2, all_sum20, all_eps80, purity

    is_cand = (t_arr == 'PAYMENT') | is_tc_all
    is_tr = is_tr_all
    is_co = (t_arr == 'CASH_OUT')

    ow24, ow96, om1, om2, os20, oep, opur = query_cust_side(origs, is_cand, orig_cust_tot)
    dw24, dw96, dm1, dm2, ds20, dep, dpur = query_cust_side(dests, is_tr, dest_cust_tot)

    mule_other_30d_max = np.where(is_tr, dm1, np.where(is_co, om1, -1.0)).astype(np.float32)
    mule_other_30d_eps = np.where(is_tr, dep, np.where(is_co, oep, -1.0)).astype(np.float32)
    mule_30d_purity = np.where(is_tr, dpur, np.where(is_co, opur, -1.0)).astype(np.float32)

    # 2-hop propagation across hung6 (`eff_bn == 1`) + split/merge partners
    chain_mule_30d_max = mule_other_30d_max.copy()
    chain_mule_30d_eps = mule_other_30d_eps.copy()
    chain_mule_30d_purity = mule_30d_purity.copy()

    vf = (hn6 >= 0) & (links6['hung6_fwd_eff_bn'].values == 1) & (is_tr | is_co)
    vb = (hp6 >= 0) & (links6['hung6_bwd_eff_bn'].values == 1) & (is_tr | is_co)
    for _ in range(2):
        for arr in (chain_mule_30d_max, chain_mule_30d_eps, chain_mule_30d_purity):
            if np.any(vf):
                arr[vf] = np.maximum(arr[vf], arr[hn6[vf]])
            if np.any(vb):
                arr[vb] = np.maximum(arr[vb], arr[hp6[vb]])
            for p_col in (sp1, sp2, mg1, mg2):
                vp = (p_col >= 0) & (is_tr | is_co)
                if np.any(vp):
                    arr[vp] = np.maximum(arr[vp], arr[p_col[vp]])

    return {
        'cust_orig_w24_max': ow24, 'cust_orig_w96_max': ow96,
        'cust_orig_all30d_max': om1, 'cust_orig_all30d_top2': om2,
        'cust_orig_all30d_sum_gt20': os20, 'cust_orig_all30d_eps_gt80': oep,
        'cust_orig_30d_purity': opur,
        'cust_dest_w24_max': dw24, 'cust_dest_w96_max': dw96,
        'cust_dest_all30d_max': dm1, 'cust_dest_all30d_top2': dm2,
        'cust_dest_all30d_sum_gt20': ds20, 'cust_dest_all30d_eps_gt80': dep,
        'cust_dest_30d_purity': dpur,
        'mule_role_other_30d_max': mule_other_30d_max,
        'mule_role_other_30d_eps': mule_other_30d_eps,
        'mule_role_30d_purity': mule_30d_purity,
        'chain_mule_other_30d_max': chain_mule_30d_max,
        'chain_mule_other_30d_eps': chain_mule_30d_eps,
        'chain_mule_30d_purity': chain_mule_30d_purity,
    }


def _split_merge_beliefs(links6: pd.DataFrame, p_vec: np.ndarray) -> dict[str, np.ndarray]:
    n = len(p_vec)
    sp1, sp2 = links6['split_p1'].values, links6['split_p2'].values
    mg1, mg2 = links6['merge_p1'].values, links6['merge_p2'].values

    def pair_mm(a: np.ndarray, b: np.ndarray):
        has = (a >= 0) | (b >= 0)
        pa = np.where(a >= 0, p_vec[np.maximum(a, 0)], -1.0)
        pb = np.where(b >= 0, p_vec[np.maximum(b, 0)], -1.0)
        pmx = np.where(has, np.maximum(pa, pb), -1.0).astype(np.float32)
        pa_m = np.where(a >= 0, pa, 2.0)
        pb_m = np.where(b >= 0, pb, 2.0)
        pmn = np.where(has, np.minimum(pa_m, pb_m), -1.0).astype(np.float32)
        return pmx, pmn

    sp_max, sp_min = pair_mm(sp1, sp2)
    mg_max, mg_min = pair_mm(mg1, mg2)
    return {
        'split_p_max': sp_max, 'split_p_min': sp_min,
        'merge_p_max': mg_max, 'merge_p_min': mg_min,
    }


def build_s2_v6_features(
    df_full: pd.DataFrame, X6: pd.DataFrame, links6: pd.DataFrame,
    p_dict_all: dict[str, np.ndarray], p1_cal: np.ndarray, p1_spw: np.ndarray,
    p1_nn: np.ndarray, p6_solo_all: np.ndarray, p5_solo_all: np.ndarray
) -> np.ndarray:
    n = len(df_full)
    m_names = sorted(p_dict_all.keys())
    P_mat = np.column_stack([p_dict_all[m] for m in m_names])
    L_mat = safe_logit(P_mat)

    hn4, hp4 = links6['hung_next_tx'].values, links6['hung_prev_tx'].values
    hn6, hp6 = links6['hung6_next_tx'].values, links6['hung6_prev_tx'].values
    lf, lb = links6['link_fwd'].values, links6['link_bwd'].values

    h4_up = np.where(hp4 >= 0, p1_cal[np.maximum(hp4, 0)], -1.0).astype(np.float32)
    h4_dn = np.where(hn4 >= 0, p1_cal[np.maximum(hn4, 0)], -1.0).astype(np.float32)
    h6_up = np.where(hp6 >= 0, p1_cal[np.maximum(hp6, 0)], -1.0).astype(np.float32)
    h6_dn = np.where(hn6 >= 0, p1_cal[np.maximum(hn6, 0)], -1.0).astype(np.float32)
    b_up = np.where(lb >= 0, p1_cal[np.maximum(lb, 0)], -1.0).astype(np.float32)
    b_dn = np.where(lf >= 0, p1_cal[np.maximum(lf, 0)], -1.0).astype(np.float32)

    h6_up_spw = np.where(hp6 >= 0, p1_spw[np.maximum(hp6, 0)], -1.0).astype(np.float32)
    h6_dn_spw = np.where(hn6 >= 0, p1_spw[np.maximum(hn6, 0)], -1.0).astype(np.float32)
    h6_up_nn = np.where(hp6 >= 0, p1_nn[np.maximum(hp6, 0)], -1.0).astype(np.float32)
    h6_dn_nn = np.where(hn6 >= 0, p1_nn[np.maximum(hn6, 0)], -1.0).astype(np.float32)

    # Multi-hop chain summaries along hung6
    chain6_max = p1_cal.astype(np.float32).copy()
    chain6_root = p1_cal.astype(np.float32).copy()
    chain6_sink = p1_cal.astype(np.float32).copy()
    cf = hn6.copy()
    for _ in range(5):
        v = cf >= 0
        if not np.any(v):
            break
        vt = cf[v]
        chain6_max[v] = np.maximum(chain6_max[v], p1_cal[vt].astype(np.float32))
        chain6_sink[v] = p1_cal[vt].astype(np.float32)
        cf[v] = hn6[vt]
    cb = hp6.copy()
    for _ in range(5):
        v = cb >= 0
        if not np.any(v):
            break
        vs = cb[v]
        chain6_max[v] = np.maximum(chain6_max[v], p1_cal[vs].astype(np.float32))
        chain6_root[v] = p1_cal[vs].astype(np.float32)
        cb[v] = hp6[vs]

    # Also keep hung4 chain max for zero backward regression
    chain4_max = p1_cal.astype(np.float32).copy()
    cf4, cb4 = hn4.copy(), hp4.copy()
    for _ in range(5):
        vf4 = cf4 >= 0
        if np.any(vf4):
            chain4_max[vf4] = np.maximum(chain4_max[vf4], p1_cal[cf4[vf4]].astype(np.float32))
            cf4[vf4] = hn4[cf4[vf4]]
        vb4 = cb4 >= 0
        if np.any(vb4):
            chain4_max[vb4] = np.maximum(chain4_max[vb4], p1_cal[cb4[vb4]].astype(np.float32))
            cb4[vb4] = hp4[cb4[vb4]]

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

    cust_30d = _customer_only_purity_30d(df_full, p1_cal, links6)
    comp6_in = _compute_collision_competitor_links(df_full, hn6, p1_cal, min_ratio=0.895, max_dt=36)
    comp4_in = _compute_collision_competitor_links(df_full, hn4, p1_cal, min_ratio=0.84, max_dt=48)
    sm_bel = _split_merge_beliefs(links6, p1_cal)

    has_s6 = p6_solo_all > 0.0
    has_s5 = p5_solo_all > 0.0

    s2 = {}
    for i, m in enumerate(m_names):
        s2[f'p1_{m}'] = P_mat[:, i].astype(np.float32)
        s2[f'l1_{m}'] = L_mat[:, i].astype(np.float32)

    s2.update({
        'p1_cal': p1_cal.astype(np.float32), 'l1_cal': safe_logit(p1_cal),
        'p1_spw': p1_spw.astype(np.float32), 'l1_spw': safe_logit(p1_spw),
        'p1_nn': p1_nn.astype(np.float32), 'l1_nn': safe_logit(p1_nn),
        'v6_solo_prob': np.where(has_s6, p6_solo_all, -1.0).astype(np.float32),
        'v6_solo_logit': np.where(has_s6, safe_logit(p6_solo_all), -16.0).astype(np.float32),
        'v5_solo_prob': np.where(has_s5, p5_solo_all, -1.0).astype(np.float32),
        'p1_std': P_mat.std(axis=1).astype(np.float32),
        'p1_range': (P_mat.max(axis=1) - P_mat.min(axis=1)).astype(np.float32),
        'l1_std': L_mat.std(axis=1).astype(np.float32),
        'h_up_p1': h4_up, 'h_dn_p1': h4_dn,
        'hung6_up_p1': h6_up, 'hung6_dn_p1': h6_dn,
        'b_up_p1': b_up, 'b_dn_p1': b_dn,
        'h6_up_spw': h6_up_spw, 'h6_dn_spw': h6_dn_spw,
        'h6_up_nn': h6_up_nn, 'h6_dn_nn': h6_dn_nn,
        'h6_up_logit': np.where(hp6 >= 0, safe_logit(np.maximum(h6_up, 0.0)), -16.0).astype(np.float32),
        'h6_dn_logit': np.where(hn6 >= 0, safe_logit(np.maximum(h6_dn, 0.0)), -16.0).astype(np.float32),
        'chain6_max_p1': chain6_max, 'chain6_root_p1': chain6_root, 'chain6_sink_p1': chain6_sink,
        'chain4_max_p1': chain4_max,
        'joint_pt6_up_prod': np.where(h6_up >= 0, p1_cal * h6_up, -1.0).astype(np.float32),
        'joint_pt6_dn_prod': np.where(h6_dn >= 0, p1_cal * h6_dn, -1.0).astype(np.float32),
        'hung6_comp_in_max_p1': comp6_in,
        'comp4_in_max_p1': comp4_in,
        'dn6_minus_comp_in_p1': np.where((h6_dn >= 0) & (comp6_in >= 0), h6_dn - comp6_in, 0.0).astype(np.float32),
        'o_w1_p1_sum': o_w1_sum[inv_o], 'o_w1_p1_max': o_w1_max[inv_o],
        'o_w3_p1_sum': o_w3_sum[inv_o], 'o_w3_p1_max': o_w3_max[inv_o],
        'o_w6_p1_sum': o_w6_sum[inv_o], 'o_w6_p1_max': o_w6_max[inv_o],
        'o_w24_p1_sum': o_w24_sum[inv_o], 'o_w24_p1_max': o_w24_max[inv_o],
    })
    s2.update(cust_30d)
    s2.update(sm_bel)

    ctx_cols = [
        'amount', 'log_amt', 'is_micro_12', 'in_burst_deadzone_12_52', 'pay_dist_from_deadzone',
        'dist_sim_start', 'dist_sim_end', 'hour',
        'orig_n_total', 'dest_n_total', 'orig_is_ephem_le6', 'dest_is_ephem_le6', 'dest_is_sink1',
        'pair_undir_cnt', 'pair_undir_span', 'is_new_pair_24h', 'is_eff_new_pair', 'is_fraud_only_repeat_agent', 'dt_nearest_pair',
        'orig_type_loyalty_loo', 'orig_mod_loyalty_loo', 'loyalty_broken_strict',
        'orig_clean_cash_agents', 'orig_cash_agent_conc',
        'amt_to_clean_med', 'amt_to_clean_mod_med', 'amt_to_clean_mod_max_loo',
        'amt_to_ot_loo_max', 'amt_to_cot_med', 'amt_to_cot_max_loo', 'amt_to_cot_q75_loo', 'log_amt_z_cot_loo',
        'orig_hour_circ_dist', 'orig_min_dist_clean_h', 'type_min_dist_clean_h',
        'hour_gap_log_pval', 'type_hour_gap_log_pval', 'clean_h_pm1_frac',
        'dest_w24_pt_cnt', 'orig_w24_pt_cnt', 'ato_solo_score', 'smooth_ato_logodds_proxy',
        'joint_personal_chisq', 'solo_loyal_agent_shock', 'co_interarrival_min',
        'solo_off_hour_med_shock', 'solo_wallet_drain_shock',
        'cust_in_b24', 'cust_in_b72', 'amt_to_cust_in_b24', 'amt_to_cust_in_b72', 'cust_f24_replenish_ratio', 'h_since_cust_in_cap72',
        'mule_w24_max_in_acm', 'mule_w48_max_in_acm', 'mule_w48_max_in_otmax', 'mule_w48_max_in_hdist', 'mule_w48_comp_cnt',
        'pt_split_in', 'pt_split_out', 'pt_merge_in', 'pt_merge_out',
        'w0_orig_pay', 'w3_orig_m12', 'w6_orig_m12', 'pay_w4_min_amt', 'pay_w4_max_min_ratio',
        'w12_orig_ntr', 'w24_orig_nco', 'tr_cadence_w1_over_w12', 'w12_ntr_cv', 'w6_np_drain_to_clean_med',
        'hung_fwd_ratio', 'hung_fwd_dt', 'hung_fwd_bn', 'hung_bwd_ratio', 'hung_bwd_dt', 'hung_bwd_bn',
        'hung6_fwd_ratio', 'hung6_fwd_dt', 'hung6_fwd_eff_bn', 'hung6_bwd_ratio', 'hung6_bwd_dt', 'hung6_bwd_eff_bn',
        'hung6_in_tight_90_995', 'hung6_skim_dev_952', 'hung6_comp_in_tight', 'hung6_comp_out_tight',
        'pt_competing_in_cnt', 'pt_competing_out_cnt', 'pt_out_is_structuring',
        'orig_split_flow_ratio_w12', 'dest_split_flow_ratio_w12',
        'orig_clean_channel_share', 'dest_clean_channel_share',
        'orig_structural_mule_purity', 'dest_structural_mule_purity',
        'orig_loeo_tight_mule_eps', 'dest_loeo_tight_mule_eps',
        'orig_loeo_mule_purity', 'dest_loeo_mule_purity',
        'hybrid_citizen_routine_pt_guard',
        'orig_loeo_pure_mule_cnt', 'dest_loeo_pure_mule_cnt', 'orig_loeo_mule_eps', 'dest_loeo_mule_eps',
        'chain_loeo_max_mule_eps', 'is_1hop_clean_dest_past_victim', 'chain_total_hops',
        'up_amt_cm_med', 'up_w12_ntr', 'up_min_hdist', 'dn_is_new_pair', 'dn_loy_broken',
        'hung6_up_acm', 'hung6_up_hdist', 'hung6_up_ato', 'split_merge_partner_max_acm', 'split_merge_partner_max_ato',
    ]
    for c in ctx_cols:
        s2[c] = X6[c].values.astype(np.float32)

    return pd.DataFrame(s2).to_numpy().astype(np.float32)


def build_round2_s3_v6(S2_base: np.ndarray, df_full: pd.DataFrame, links6: pd.DataFrame, p2_cons: np.ndarray) -> np.ndarray:
    hn6 = links6['hung6_next_tx'].values
    hp6 = links6['hung6_prev_tx'].values
    s2_up = np.where(hp6 >= 0, p2_cons[np.maximum(hp6, 0)], -1.0).astype(np.float32)
    s2_dn = np.where(hn6 >= 0, p2_cons[np.maximum(hn6, 0)], -1.0).astype(np.float32)

    s2_chain_max = p2_cons.astype(np.float32).copy()
    cf = hn6.copy()
    for _ in range(5):
        v = cf >= 0
        if not np.any(v):
            break
        vt = cf[v]
        s2_chain_max[v] = np.maximum(s2_chain_max[v], p2_cons[vt].astype(np.float32))
        cf[v] = hn6[vt]
    cb = hp6.copy()
    for _ in range(5):
        v = cb >= 0
        if not np.any(v):
            break
        vs = cb[v]
        s2_chain_max[v] = np.maximum(s2_chain_max[v], p2_cons[vs].astype(np.float32))
        cb[v] = hp6[vs]

    cust2 = _customer_only_purity_30d(df_full, p2_cons, links6)
    comp2 = _compute_collision_competitor_links(df_full, hn6, p2_cons, min_ratio=0.895, max_dt=36)
    sm2 = _split_merge_beliefs(links6, p2_cons)

    r2_mat = np.column_stack([
        p2_cons.astype(np.float32),
        safe_logit(p2_cons),
        s2_up, s2_dn,
        np.where(hp6 >= 0, safe_logit(np.maximum(s2_up, 0.0)), -16.0).astype(np.float32),
        np.where(hn6 >= 0, safe_logit(np.maximum(s2_dn, 0.0)), -16.0).astype(np.float32),
        s2_chain_max,
        comp2,
        sm2['split_p_max'], sm2['split_p_min'], sm2['merge_p_max'], sm2['merge_p_min'],
        cust2['cust_orig_w24_max'], cust2['cust_orig_w96_max'], cust2['cust_orig_all30d_max'],
        cust2['cust_orig_all30d_eps_gt80'], cust2['cust_orig_30d_purity'],
        cust2['cust_dest_w24_max'], cust2['cust_dest_w96_max'], cust2['cust_dest_all30d_max'],
        cust2['cust_dest_all30d_eps_gt80'], cust2['cust_dest_30d_purity'],
        cust2['mule_role_other_30d_max'], cust2['mule_role_30d_purity'],
        cust2['chain_mule_other_30d_max'], cust2['chain_mule_30d_purity'],
    ])
    return np.hstack([S2_base, r2_mat])


def get_5_regimes(df: pd.DataFrame, X_slice: pd.DataFrame, L_slice: pd.DataFrame) -> dict[str, np.ndarray]:
    tp = df['type'].values
    is_pay = tp == 'PAYMENT'
    is_tr = tp == 'TRANSFER'
    is_co = tp == 'CASH_OUT'

    tr_pt_cond = (
        (L_slice['hung6_next_tx'].values >= 0) | (L_slice['hung6_prev_tx'].values >= 0) |
        (L_slice['hung_next_tx'].values >= 0) | (L_slice['hung_prev_tx'].values >= 0) |
        (X_slice['pt_split_in'].values == 1) | (X_slice['pt_merge_in'].values == 1)
    )
    co_pt_cond = (
        (L_slice['hung6_prev_tx'].values >= 0) | (L_slice['hung_prev_tx'].values >= 0) |
        (X_slice['pt_split_out'].values == 1) | (X_slice['pt_merge_out'].values == 1)
    )
    return {
        'PAYMENT': is_pay,
        'TR_PT': is_tr & tr_pt_cond,
        'TR_SOLO': is_tr & (~tr_pt_cond),
        'CO_PT': is_co & co_pt_cond,
        'CO_SOLO': is_co & (~co_pt_cond),
    }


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

    X6 = pl.read_parquet(f"{DATA_DIR}/features_v6_champ.parquet").to_pandas()
    L6 = pl.read_parquet(f"{DATA_DIR}/graph_links_v6.parquet").to_pandas()
    folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
    cand_tr = train_pd['type'].isin(CANDIDATE_TYPES).values
    cand_te = test_pd['type'].isin(CANDIDATE_TYPES).values
    y_tr = train_pd['isFraud'].values

    # Load all 32 Strictly-OOF Stage-1 Models (7 v6 + 5 v5 + 20 v4/v3/v2)
    s1_names = [
        'lgb_v6_spec', 'lgb_v6_spw', 'xgb_v6_spec', 'cat_v6_spec', 'cat_v6_uni', 'cat_v6_spw', 'nn_v6_cal',
        'lgb_v5_spec', 'lgb_v5_uni', 'xgb_v5_spec', 'cat_v5_spec', 'nn_v5_cal',
        'lgb_v4_uni', 'lgb_v4_spec', 'lgb_v4_spw',
        'cat_v4_uni', 'cat_v4_spec', 'cat_v4_spw',
        'xgb_v4_uni', 'xgb_v4_spec', 'nn_v4_cal', 'nn_v4_spw',
        'lgb_v3_uni', 'lgb_v3_spec', 'lgb_v3_spw',
        'cat_v3_uni', 'cat_v3_spec', 'cat_v3_spw',
        'lgb_v2_spec', 'cat_v2_spec', 'xgb_v2_spec', 'nn_v2',
    ]
    oof_s1, test_s1, p_dict_all = {}, {}, {}
    print("=== LOADING 32 PURE STAGE-1 MODELS (v6 + v5 + v4 + v3 + v2) ===", flush=True)
    f4 = folds == 4
    for m in s1_names:
        o = np.load(f"{OUT_DIR}/oof_{m}.npy")
        t = np.load(f"{OUT_DIR}/test_{m}.npy")
        o[~cand_tr] = 0.0
        t[~cand_te] = 0.0
        oof_s1[m], test_s1[m] = o, t
        p_dict_all[m] = np.concatenate([o, t])
        print(f"  {m:13s}: PR={average_precision_score(y_tr, o):.8f} | ROC={roc_auc_score(y_tr, o):.10f} || F4 ROC={roc_auc_score(y_tr[f4], o[f4]):.10f}", flush=True)

    oof_s6 = np.load(f"{OUT_DIR}/oof_v6_solo_spec.npy")
    te_s6 = np.load(f"{OUT_DIR}/test_v6_solo_spec.npy")
    oof_s5 = np.load(f"{OUT_DIR}/oof_v5_solo_spec.npy")
    te_s5 = np.load(f"{OUT_DIR}/test_v5_solo_spec.npy")
    p6_solo_all = np.concatenate([oof_s6, te_s6])
    p5_solo_all = np.concatenate([oof_s5, te_s5])

    cal_keys = [
        'lgb_v6_spec', 'xgb_v6_spec', 'cat_v6_spec', 'cat_v6_uni', 'nn_v6_cal',
        'lgb_v5_spec', 'cat_v5_spec', 'xgb_v5_spec', 'nn_v5_cal',
        'lgb_v4_uni', 'cat_v4_spec', 'cat_v4_uni', 'xgb_v4_spec', 'nn_v4_cal',
        'cat_v3_spec', 'lgb_v3_spec',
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
                return 10000.0 * log_loss(yt, p) + 0.30 * np.sum((w - 1.0 / len(w)) ** 2)

            v0 = np.append(np.ones(len(cal_keys)) / len(cal_keys), 0.72)
            res = minimize(obj, v0, method='L-BFGS-B', bounds=[(0.0, 1.0)] * len(v0), options={'ftol': 1e-12, 'maxiter': 300})
            w = np.maximum(res.x[:-1], 0.0)
            w /= np.sum(w)
            a = np.clip(res.x[-1], 0.0, 1.0)
            oof_p1_cal[va_c] = a * (O_cal[va_c] @ w) + (1.0 - a) * expit(LO_cal[va_c] @ w)
            te_p1_cal[t_te_m] += (a * (T_cal[t_te_m] @ w) + (1.0 - a) * expit(LT_cal[t_te_m] @ w)) / N_FOLDS

    oof_p1_spw = (
        0.30 * oof_s1['cat_v6_spw'] + 0.25 * oof_s1['lgb_v6_spw'] +
        0.18 * oof_s1['cat_v4_spw'] + 0.15 * oof_s1['lgb_v4_spw'] + 0.12 * oof_s1['nn_v4_spw']
    )
    te_p1_spw = (
        0.30 * test_s1['cat_v6_spw'] + 0.25 * test_s1['lgb_v6_spw'] +
        0.18 * test_s1['cat_v4_spw'] + 0.15 * test_s1['lgb_v4_spw'] + 0.12 * test_s1['nn_v4_spw']
    )
    oof_p1_nn = 0.50 * oof_s1['nn_v6_cal'] + 0.30 * oof_s1['nn_v5_cal'] + 0.20 * oof_s1['nn_v4_cal']
    te_p1_nn = 0.50 * test_s1['nn_v6_cal'] + 0.30 * test_s1['nn_v5_cal'] + 0.20 * test_s1['nn_v4_cal']

    evaluate_predictions(train_pd, oof_p1_cal, folds, label="v6 Stage-1 Consensus (32 Models)")

    print("\nBuilding v6 Purity-Aware 30-Day Transductive Stage-2 Matrix...", flush=True)
    S2_base = build_s2_v6_features(
        full_pd, X6, L6, p_dict_all,
        np.concatenate([oof_p1_cal, te_p1_cal]),
        np.concatenate([oof_p1_spw, te_p1_spw]),
        np.concatenate([oof_p1_nn, te_p1_nn]),
        p6_solo_all, p5_solo_all
    )

    full_o = full_pd['nameOrig'].values.astype(np.int64)
    full_d = full_pd['nameDest'].values.astype(np.int64)
    full_s = full_pd['step'].values.astype(np.int64)
    t_ids = X6['type_id'].values.astype(np.int8)
    enp = X6['is_eff_new_pair'].values.astype(np.int32)
    clean_pair = (X6['orig_clean_tx_cnt'].values, X6['dest_clean_tx_cnt'].values)

    fold_rep = {
        f: compute_nested_reputation_v6(full_o, full_d, full_s, t_ids, enp, clean_pair, L6, y_tr, folds, outer_val_fold=f)
        for f in range(N_FOLDS)
    }
    full_rep = compute_nested_reputation_v6(full_o, full_d, full_s, t_ids, enp, clean_pair, L6, y_tr, folds, outer_val_fold=None)

    def get_M(base_mat, rep_m, mask_b, is_test=False):
        if not is_test:
            return np.hstack([base_mat[:n_tr][mask_b], rep_m[:n_tr][mask_b]])
        else:
            return np.hstack([base_mat[n_tr:][mask_b], rep_m[n_tr:][mask_b]])

    # =========================================================================
    # STAGE-2 FAMILY 1: PER-TYPE SPECIALISTS (LGB, GPU CatBoost, XGB, GPU ResMLP)
    # =========================================================================
    lgb_cfg = {'PAYMENT': (15, 30), 'TRANSFER': (31, 25), 'CASH_OUT': (31, 20)}
    cat_cfg = {'PAYMENT': (5, 8.0), 'TRANSFER': (6, 8.0), 'CASH_OUT': (6, 8.0)}
    xgb_cfg = {'PAYMENT': (4, 5.0), 'TRANSFER': (5, 5.0), 'CASH_OUT': (5, 4.0)}

    pt_s2_keys = ['s2_v6_pt_lgb', 's2_v6_pt_cat', 's2_v6_pt_xgb', 's2_v6_pt_nn']
    if all(os.path.exists(f"{OUT_DIR}/oof_{nm}.npy") and os.path.exists(f"{OUT_DIR}/test_{nm}.npy") for nm in pt_s2_keys):
        print("\nLoading saved Stage-2 Per-Type models...", flush=True)
        oof_s2_lgb, te_s2_lgb = np.load(f"{OUT_DIR}/oof_s2_v6_pt_lgb.npy"), np.load(f"{OUT_DIR}/test_s2_v6_pt_lgb.npy")
        oof_s2_cat, te_s2_cat = np.load(f"{OUT_DIR}/oof_s2_v6_pt_cat.npy"), np.load(f"{OUT_DIR}/test_s2_v6_pt_cat.npy")
        oof_s2_xgb, te_s2_xgb = np.load(f"{OUT_DIR}/oof_s2_v6_pt_xgb.npy"), np.load(f"{OUT_DIR}/test_s2_v6_pt_xgb.npy")
        oof_s2_nn, te_s2_nn = np.load(f"{OUT_DIR}/oof_s2_v6_pt_nn.npy"), np.load(f"{OUT_DIR}/test_s2_v6_pt_nn.npy")
    else:
        print("\n--- Training Stage-2 Per-Type Specialists (v6) ---", flush=True)
        oof_s2_lgb, te_s2_lgb = np.zeros(n_tr), np.zeros(n_te)
        oof_s2_cat, te_s2_cat = np.zeros(n_tr), np.zeros(n_te)
        oof_s2_xgb, te_s2_xgb = np.zeros(n_tr), np.zeros(n_te)
        oof_s2_nn, te_s2_nn = np.zeros(n_tr), np.zeros(n_te)

        for t_name in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
            t_tr_m = (train_pd['type'].values == t_name)
            t_te_m = (test_pd['type'].values == t_name)
            nl, mcs = lgb_cfg[t_name]
            p_lgb_base = {
                'objective': 'binary', 'metric': 'binary_logloss', 'learning_rate': 0.02,
                'num_leaves': nl, 'max_depth': 6, 'min_child_samples': mcs,
                'subsample': 0.85, 'subsample_freq': 1, 'colsample_bytree': 0.72,
                'reg_alpha': 1.5, 'reg_lambda': 6.0, 'n_jobs': 8, 'verbose': -1,
            }
            cdv, cl2 = cat_cfg[t_name]
            xdp, xmcw = xgb_cfg[t_name]
            p_xgb = {
                'objective': 'binary:logistic', 'eval_metric': 'logloss', 'tree_method': 'hist',
                'nthread': 8, 'learning_rate': 0.022, 'max_depth': xdp, 'min_child_weight': xmcw,
                'subsample': 0.85, 'colsample_bytree': 0.72, 'reg_alpha': 1.5, 'reg_lambda': 6.0, 'seed': 7300,
            }
            te_l_cv, te_c_cv, te_x_cv, te_n_cv = np.zeros(t_te_m.sum()), np.zeros(t_te_m.sum()), np.zeros(t_te_m.sum()), np.zeros(t_te_m.sum())
            it_l, it_c, it_x, ep_n = [], [], [], []

            for f in range(N_FOLDS):
                tr_m, va_m = (folds != f) & t_tr_m, (folds == f) & t_tr_m
                Xtr = get_M(S2_base, fold_rep[f], tr_m, False)
                Xva = get_M(S2_base, fold_rep[f], va_m, False)
                Xte = get_M(S2_base, fold_rep[f], t_te_m, True)
                yt, yv = y_tr[tr_m], y_tr[va_m]

                # LGB (2 seeds/fold)
                va_l_acc, te_l_acc = np.zeros(len(Xva)), np.zeros(len(Xte))
                for sd in [7100, 7150]:
                    dl, dv = lgb.Dataset(Xtr, label=yt), lgb.Dataset(Xva, label=yv)
                    bl = lgb.train({**p_lgb_base, 'random_state': sd + f}, dl, num_boost_round=1500,
                                   valid_sets=[dv], callbacks=[lgb.early_stopping(80, verbose=False)])
                    it_l.append(bl.best_iteration)
                    va_l_acc += bl.predict(Xva, num_iteration=bl.best_iteration) / 2.0
                    te_l_acc += bl.predict(Xte, num_iteration=bl.best_iteration) / 2.0
                oof_s2_lgb[va_m] = va_l_acc
                te_l_cv += te_l_acc / N_FOLDS

                # CatBoost GPU (2 seeds/fold)
                va_c_acc, te_c_acc = np.zeros(len(Xva)), np.zeros(len(Xte))
                for sd in [7200, 7250]:
                    cb = CatBoostClassifier(iterations=1800, learning_rate=0.03, depth=cdv, l2_leaf_reg=cl2,
                                            loss_function='Logloss', eval_metric='Logloss', task_type='GPU',
                                            random_seed=sd + f, verbose=False)
                    cb.fit(Xtr, yt, eval_set=(Xva, yv), early_stopping_rounds=100, verbose=False)
                    it_c.append(cb.get_best_iteration())
                    va_c_acc += cb.predict_proba(Xva)[:, 1] / 2.0
                    te_c_acc += cb.predict_proba(Xte)[:, 1] / 2.0
                oof_s2_cat[va_m] = va_c_acc
                te_c_cv += te_c_acc / N_FOLDS

                # XGB
                dx_tr, dx_va, dx_te = xgb.DMatrix(Xtr, label=yt), xgb.DMatrix(Xva, label=yv), xgb.DMatrix(Xte)
                bx = xgb.train(p_xgb, dx_tr, num_boost_round=1500, evals=[(dx_va, 'val')], early_stopping_rounds=80, verbose_eval=False)
                it_x.append(bx.best_iteration + 1)
                oof_s2_xgb[va_m] = bx.predict(dx_va, iteration_range=(0, bx.best_iteration + 1))
                te_x_cv += bx.predict(dx_te, iteration_range=(0, bx.best_iteration + 1)) / N_FOLDS

                # GPU ResMLP
                vp, tp, bep = train_meta_nn_gpu(Xtr, yt, Xva, yv, Xte, device, epochs=16, seed=7400 + f)
                oof_s2_nn[va_m] = vp
                te_n_cv += tp / N_FOLDS
                ep_n.append(bep)

            Xft_tr = get_M(S2_base, full_rep, t_tr_m, False)
            Xft_te = get_M(S2_base, full_rep, t_te_m, True)
            dx_ft_tr, dx_ft_te = xgb.DMatrix(Xft_tr, label=y_tr[t_tr_m]), xgb.DMatrix(Xft_te)
            te_l_ft, te_c_ft, te_x_ft, te_n_ft = np.zeros_like(te_l_cv), np.zeros_like(te_l_cv), np.zeros_like(te_l_cv), np.zeros_like(te_l_cv)

            for sd in [7501, 7502]:
                blf = lgb.train({**p_lgb_base, 'random_state': sd}, lgb.Dataset(Xft_tr, label=y_tr[t_tr_m]),
                                num_boost_round=max(int(np.mean(it_l) * 1.12), 120))
                te_l_ft += blf.predict(Xft_te) / 2.0

                cbf = CatBoostClassifier(iterations=max(int(np.mean(it_c) * 1.12), 200), learning_rate=0.03, depth=cdv, l2_leaf_reg=cl2,
                                         loss_function='Logloss', task_type='GPU', random_seed=sd, verbose=False)
                cbf.fit(Xft_tr, y_tr[t_tr_m], verbose=False)
                te_c_ft += cbf.predict_proba(Xft_te)[:, 1] / 2.0

                bxf = xgb.train({**p_xgb, 'seed': sd}, dx_ft_tr, num_boost_round=max(int(np.mean(it_x) * 1.12), 120))
                te_x_ft += bxf.predict(dx_ft_te) / 2.0

                _, tpn, _ = train_meta_nn_gpu(Xft_tr, y_tr[t_tr_m], None, None, Xft_te, device,
                                              epochs=max(int(np.round(np.mean(ep_n))) + 1, 12), seed=sd)
                te_n_ft += tpn / 2.0

            te_s2_lgb[t_te_m] = 0.5 * te_l_cv + 0.5 * te_l_ft
            te_s2_cat[t_te_m] = 0.5 * te_c_cv + 0.5 * te_c_ft
            te_s2_xgb[t_te_m] = 0.5 * te_x_cv + 0.5 * te_x_ft
            te_s2_nn[t_te_m] = 0.5 * te_n_cv + 0.5 * te_n_ft
            print(f"  S2-PT {t_name:8s}: LGB(PR={average_precision_score(y_tr[t_tr_m], oof_s2_lgb[t_tr_m]):.6f}, ROC={roc_auc_score(y_tr[t_tr_m], oof_s2_lgb[t_tr_m]):.8f}) | "
                  f"CAT(PR={average_precision_score(y_tr[t_tr_m], oof_s2_cat[t_tr_m]):.6f}, ROC={roc_auc_score(y_tr[t_tr_m], oof_s2_cat[t_tr_m]):.8f})", flush=True)

        for nm, oo, tt in [
            ('s2_v6_pt_lgb', oof_s2_lgb, te_s2_lgb), ('s2_v6_pt_cat', oof_s2_cat, te_s2_cat),
            ('s2_v6_pt_xgb', oof_s2_xgb, te_s2_xgb), ('s2_v6_pt_nn', oof_s2_nn, te_s2_nn),
        ]:
            print(f"  GLOBAL {nm:13s}: PR={average_precision_score(y_tr, oo):.8f} | ROC={roc_auc_score(y_tr, oo):.10f}", flush=True)
            np.save(f"{OUT_DIR}/oof_{nm}.npy", oo)
            np.save(f"{OUT_DIR}/test_{nm}.npy", tt)

    # =========================================================================
    # STAGE-2 FAMILY 2: 5-REGIME MIXTURE-OF-EXPERTS (s2_v6_moe_lgb, s2_v6_moe_cat)
    # =========================================================================
    reg_tr = get_5_regimes(train_pd, X6.iloc[:n_tr], L6.iloc[:n_tr])
    reg_te = get_5_regimes(test_pd, X6.iloc[n_tr:], L6.iloc[n_tr:])

    moe_s2_keys = ['s2_v6_moe_lgb', 's2_v6_moe_cat']
    if all(os.path.exists(f"{OUT_DIR}/oof_{nm}.npy") and os.path.exists(f"{OUT_DIR}/test_{nm}.npy") for nm in moe_s2_keys):
        print("\nLoading saved Stage-2 MoE models...", flush=True)
        oof_s2_mlgb, te_s2_mlgb = np.load(f"{OUT_DIR}/oof_s2_v6_moe_lgb.npy"), np.load(f"{OUT_DIR}/test_s2_v6_moe_lgb.npy")
        oof_s2_mcat, te_s2_mcat = np.load(f"{OUT_DIR}/oof_s2_v6_moe_cat.npy"), np.load(f"{OUT_DIR}/test_s2_v6_moe_cat.npy")
    else:
        print("\n--- Training Stage-2 5-Regime MoE Specialists (LGB & GPU CatBoost) ---", flush=True)
        oof_s2_mlgb, te_s2_mlgb = np.zeros(n_tr), np.zeros(n_te)
        oof_s2_mcat, te_s2_mcat = np.zeros(n_tr), np.zeros(n_te)

        # Reuse PAYMENT from s2_v6_pt for clean continuity, train dedicated experts for 4 TR/CO regimes!
        oof_s2_mlgb[reg_tr['PAYMENT']] = oof_s2_lgb[reg_tr['PAYMENT']]
        te_s2_mlgb[reg_te['PAYMENT']] = te_s2_lgb[reg_te['PAYMENT']]
        oof_s2_mcat[reg_tr['PAYMENT']] = oof_s2_cat[reg_tr['PAYMENT']]
        te_s2_mcat[reg_te['PAYMENT']] = te_s2_cat[reg_te['PAYMENT']]

        moe_cfgs = {
            'TR_PT':   {'nl': 31, 'md': 6, 'mcs': 20, 'cd': 6, 'cl2': 8.0, 'n_sd': 2},
            'TR_SOLO': {'nl': 23, 'md': 5, 'mcs': 15, 'cd': 5, 'cl2': 8.0, 'n_sd': 2},
            'CO_PT':   {'nl': 31, 'md': 6, 'mcs': 20, 'cd': 6, 'cl2': 8.0, 'n_sd': 2},
            'CO_SOLO': {'nl': 15, 'md': 4, 'mcs': 15, 'cd': 5, 'cl2': 9.0, 'n_sd': 3},
        }
        for r_name, cfg in moe_cfgs.items():
            rm_tr, rm_te = reg_tr[r_name], reg_te[r_name]
            p_lgb_r = {
                'objective': 'binary', 'metric': 'binary_logloss', 'learning_rate': 0.02,
                'num_leaves': cfg['nl'], 'max_depth': cfg['md'], 'min_child_samples': cfg['mcs'],
                'subsample': 0.85, 'subsample_freq': 1, 'colsample_bytree': 0.72,
                'reg_alpha': 1.5, 'reg_lambda': 6.0, 'n_jobs': 8, 'verbose': -1,
            }
            te_l_cv, te_c_cv = np.zeros(rm_te.sum()), np.zeros(rm_te.sum())
            it_l, it_c = [], []
            n_sd = cfg['n_sd']

            for f in range(N_FOLDS):
                tr_m, va_m = (folds != f) & rm_tr, (folds == f) & rm_tr
                Xtr = get_M(S2_base, fold_rep[f], tr_m, False)
                Xva = get_M(S2_base, fold_rep[f], va_m, False)
                Xte = get_M(S2_base, fold_rep[f], rm_te, True)
                yt, yv = y_tr[tr_m], y_tr[va_m]

                va_l_acc, te_l_acc = np.zeros(len(Xva)), np.zeros(len(Xte))
                va_c_acc, te_c_acc = np.zeros(len(Xva)), np.zeros(len(Xte))
                for s_i in range(n_sd):
                    dl, dv = lgb.Dataset(Xtr, label=yt), lgb.Dataset(Xva, label=yv)
                    bl = lgb.train({**p_lgb_r, 'random_state': 8100 + 30 * s_i + f}, dl, num_boost_round=1500,
                                   valid_sets=[dv], callbacks=[lgb.early_stopping(80, verbose=False)])
                    it_l.append(bl.best_iteration)
                    va_l_acc += bl.predict(Xva, num_iteration=bl.best_iteration) / n_sd
                    te_l_acc += bl.predict(Xte, num_iteration=bl.best_iteration) / n_sd

                    cb = CatBoostClassifier(iterations=1800, learning_rate=0.03, depth=cfg['cd'], l2_leaf_reg=cfg['cl2'],
                                            loss_function='Logloss', eval_metric='Logloss', task_type='GPU',
                                            random_seed=8200 + 30 * s_i + f, verbose=False)
                    cb.fit(Xtr, yt, eval_set=(Xva, yv), early_stopping_rounds=100, verbose=False)
                    it_c.append(cb.get_best_iteration())
                    va_c_acc += cb.predict_proba(Xva)[:, 1] / n_sd
                    te_c_acc += cb.predict_proba(Xte)[:, 1] / n_sd

                oof_s2_mlgb[va_m] = va_l_acc
                te_l_cv += te_l_acc / N_FOLDS
                oof_s2_mcat[va_m] = va_c_acc
                te_c_cv += te_c_acc / N_FOLDS

            Xft_tr = get_M(S2_base, full_rep, rm_tr, False)
            Xft_te = get_M(S2_base, full_rep, rm_te, True)
            te_l_ft, te_c_ft = np.zeros_like(te_l_cv), np.zeros_like(te_l_cv)
            for sd in [8501, 8502, 8503][:n_sd]:
                blf = lgb.train({**p_lgb_r, 'random_state': sd}, lgb.Dataset(Xft_tr, label=y_tr[rm_tr]),
                                num_boost_round=max(int(np.mean(it_l) * 1.12), 80))
                te_l_ft += blf.predict(Xft_te) / n_sd

                cbf = CatBoostClassifier(iterations=max(int(np.mean(it_c) * 1.12), 150), learning_rate=0.03, depth=cfg['cd'], l2_leaf_reg=cfg['cl2'],
                                         loss_function='Logloss', task_type='GPU', random_seed=sd, verbose=False)
                cbf.fit(Xft_tr, y_tr[rm_tr], verbose=False)
                te_c_ft += cbf.predict_proba(Xft_te)[:, 1] / n_sd

            te_s2_mlgb[rm_te] = 0.5 * te_l_cv + 0.5 * te_l_ft
            te_s2_mcat[rm_te] = 0.5 * te_c_cv + 0.5 * te_c_ft
            print(f"  S2-MoE [{r_name:7s}] (pos={y_tr[rm_tr].sum():4d}): LGB(ROC={roc_auc_score(y_tr[rm_tr], oof_s2_mlgb[rm_tr]):.6f}, PR={average_precision_score(y_tr[rm_tr], oof_s2_mlgb[rm_tr]):.6f}) | "
                  f"CAT(ROC={roc_auc_score(y_tr[rm_tr], oof_s2_mcat[rm_tr]):.6f}, PR={average_precision_score(y_tr[rm_tr], oof_s2_mcat[rm_tr]):.6f})", flush=True)

        for nm, oo, tt in [('s2_v6_moe_lgb', oof_s2_mlgb, te_s2_mlgb), ('s2_v6_moe_cat', oof_s2_mcat, te_s2_mcat)]:
            print(f"  GLOBAL {nm:13s}: PR={average_precision_score(y_tr, oo):.8f} | ROC={roc_auc_score(y_tr, oo):.10f}", flush=True)
            np.save(f"{OUT_DIR}/oof_{nm}.npy", oo)
            np.save(f"{OUT_DIR}/test_{nm}.npy", tt)

    # =========================================================================
    # STAGE-3 (ROUND 2): ITERATIVE BELIEF PROPAGATION (PT + MoE)
    # =========================================================================
    s3_keys = ['s3_v6_pt_lgb', 's3_v6_pt_cat', 's3_v6_pt_xgb', 's3_v6_moe_lgb', 's3_v6_moe_cat']
    if all(os.path.exists(f"{OUT_DIR}/oof_{nm}.npy") and os.path.exists(f"{OUT_DIR}/test_{nm}.npy") for nm in s3_keys):
        print("\nSkipping Stage-3 (all 5 models already saved).", flush=True)
        return

    print("\nRunning v6 Stage-3 (Round-2 Purity + 2-Hop + Split/Merge Belief Propagation)...", flush=True)
    oof_p2_cons = (
        0.25 * oof_s2_lgb + 0.25 * oof_s2_cat +
        0.20 * oof_s2_mlgb + 0.20 * oof_s2_mcat +
        0.05 * oof_s2_xgb + 0.05 * oof_s2_nn
    )
    te_p2_cons = (
        0.25 * te_s2_lgb + 0.25 * te_s2_cat +
        0.20 * te_s2_mlgb + 0.20 * te_s2_mcat +
        0.05 * te_s2_xgb + 0.05 * te_s2_nn
    )
    S3_base = build_round2_s3_v6(S2_base, full_pd, L6, np.concatenate([oof_p2_cons, te_p2_cons]))

    # Stage-3 Per-Type
    oof_s3_lgb, te_s3_lgb = np.zeros(n_tr), np.zeros(n_te)
    oof_s3_cat, te_s3_cat = np.zeros(n_tr), np.zeros(n_te)
    oof_s3_xgb, te_s3_xgb = np.zeros(n_tr), np.zeros(n_te)
    for t_name in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
        t_tr_m = (train_pd['type'].values == t_name)
        t_te_m = (test_pd['type'].values == t_name)
        nl, mcs = lgb_cfg[t_name]
        p_lgb3 = {
            'objective': 'binary', 'metric': 'binary_logloss', 'learning_rate': 0.02,
            'num_leaves': nl, 'max_depth': 6, 'min_child_samples': mcs,
            'subsample': 0.85, 'subsample_freq': 1, 'colsample_bytree': 0.72,
            'reg_alpha': 1.8, 'reg_lambda': 7.5, 'n_jobs': 8, 'verbose': -1,
        }
        cdv, _ = cat_cfg[t_name]
        xdp, xmcw = xgb_cfg[t_name]
        p_xgb3 = {
            'objective': 'binary:logistic', 'eval_metric': 'logloss', 'tree_method': 'hist',
            'nthread': 8, 'learning_rate': 0.022, 'max_depth': xdp, 'min_child_weight': xmcw,
            'subsample': 0.85, 'colsample_bytree': 0.72, 'reg_alpha': 1.8, 'reg_lambda': 7.5, 'seed': 9300,
        }
        te_l_cv, te_c_cv, te_x_cv = np.zeros(t_te_m.sum()), np.zeros(t_te_m.sum()), np.zeros(t_te_m.sum())
        it_l, it_c, it_x = [], [], []
        for f in range(N_FOLDS):
            tr_m, va_m = (folds != f) & t_tr_m, (folds == f) & t_tr_m
            Xtr = get_M(S3_base, fold_rep[f], tr_m, False)
            Xva = get_M(S3_base, fold_rep[f], va_m, False)
            Xte = get_M(S3_base, fold_rep[f], t_te_m, True)
            yt, yv = y_tr[tr_m], y_tr[va_m]

            dl, dv = lgb.Dataset(Xtr, label=yt), lgb.Dataset(Xva, label=yv)
            bl = lgb.train({**p_lgb3, 'random_state': 9100 + f}, dl, num_boost_round=1200,
                           valid_sets=[dv], callbacks=[lgb.early_stopping(80, verbose=False)])
            it_l.append(bl.best_iteration)
            oof_s3_lgb[va_m] = bl.predict(Xva, num_iteration=bl.best_iteration)
            te_l_cv += bl.predict(Xte, num_iteration=bl.best_iteration) / N_FOLDS

            cb = CatBoostClassifier(iterations=1600, learning_rate=0.03, depth=cdv, l2_leaf_reg=10.0,
                                    loss_function='Logloss', eval_metric='Logloss', task_type='GPU',
                                    random_seed=9200 + f, verbose=False)
            cb.fit(Xtr, yt, eval_set=(Xva, yv), early_stopping_rounds=100, verbose=False)
            it_c.append(cb.get_best_iteration())
            oof_s3_cat[va_m] = cb.predict_proba(Xva)[:, 1]
            te_c_cv += cb.predict_proba(Xte)[:, 1] / N_FOLDS

            dx_tr, dx_va, dx_te = xgb.DMatrix(Xtr, label=yt), xgb.DMatrix(Xva, label=yv), xgb.DMatrix(Xte)
            bx = xgb.train(p_xgb3, dx_tr, num_boost_round=1200, evals=[(dx_va, 'val')], early_stopping_rounds=80, verbose_eval=False)
            it_x.append(bx.best_iteration + 1)
            oof_s3_xgb[va_m] = bx.predict(dx_va, iteration_range=(0, bx.best_iteration + 1))
            te_x_cv += bx.predict(dx_te, iteration_range=(0, bx.best_iteration + 1)) / N_FOLDS

        Xft_tr = get_M(S3_base, full_rep, t_tr_m, False)
        Xft_te = get_M(S3_base, full_rep, t_te_m, True)
        dx_ft_tr, dx_ft_te = xgb.DMatrix(Xft_tr, label=y_tr[t_tr_m]), xgb.DMatrix(Xft_te)
        te_l_ft, te_c_ft, te_x_ft = np.zeros_like(te_l_cv), np.zeros_like(te_l_cv), np.zeros_like(te_l_cv)
        for sd in [9501, 9502]:
            blf = lgb.train({**p_lgb3, 'random_state': sd}, lgb.Dataset(Xft_tr, label=y_tr[t_tr_m]),
                            num_boost_round=max(int(np.mean(it_l) * 1.12), 120))
            te_l_ft += blf.predict(Xft_te) / 2.0

            cbf = CatBoostClassifier(iterations=max(int(np.mean(it_c) * 1.12), 200), learning_rate=0.03, depth=cdv, l2_leaf_reg=10.0,
                                     loss_function='Logloss', task_type='GPU', random_seed=sd, verbose=False)
            cbf.fit(Xft_tr, y_tr[t_tr_m], verbose=False)
            te_c_ft += cbf.predict_proba(Xft_te)[:, 1] / 2.0

            bxf = xgb.train({**p_xgb3, 'seed': sd}, dx_ft_tr, num_boost_round=max(int(np.mean(it_x) * 1.12), 120))
            te_x_ft += bxf.predict(dx_ft_te) / 2.0

        te_s3_lgb[t_te_m] = 0.5 * te_l_cv + 0.5 * te_l_ft
        te_s3_cat[t_te_m] = 0.5 * te_c_cv + 0.5 * te_c_ft
        te_s3_xgb[t_te_m] = 0.5 * te_x_cv + 0.5 * te_x_ft

    # Stage-3 MoE
    oof_s3_mlgb, te_s3_mlgb = np.zeros(n_tr), np.zeros(n_te)
    oof_s3_mcat, te_s3_mcat = np.zeros(n_tr), np.zeros(n_te)
    oof_s3_mlgb[reg_tr['PAYMENT']] = oof_s3_lgb[reg_tr['PAYMENT']]
    te_s3_mlgb[reg_te['PAYMENT']] = te_s3_lgb[reg_te['PAYMENT']]
    oof_s3_mcat[reg_tr['PAYMENT']] = oof_s3_cat[reg_tr['PAYMENT']]
    te_s3_mcat[reg_te['PAYMENT']] = te_s3_cat[reg_te['PAYMENT']]

    moe3_cfgs = {
        'TR_PT':   {'nl': 31, 'md': 6, 'mcs': 20, 'cd': 6, 'cl2': 10.0, 'n_sd': 2},
        'TR_SOLO': {'nl': 23, 'md': 5, 'mcs': 15, 'cd': 5, 'cl2': 10.0, 'n_sd': 2},
        'CO_PT':   {'nl': 31, 'md': 6, 'mcs': 20, 'cd': 6, 'cl2': 10.0, 'n_sd': 2},
        'CO_SOLO': {'nl': 15, 'md': 4, 'mcs': 15, 'cd': 5, 'cl2': 10.0, 'n_sd': 3},
    }
    for r_name, cfg in moe3_cfgs.items():
        rm_tr, rm_te = reg_tr[r_name], reg_te[r_name]
        p_lgb_r3 = {
            'objective': 'binary', 'metric': 'binary_logloss', 'learning_rate': 0.02,
            'num_leaves': cfg['nl'], 'max_depth': cfg['md'], 'min_child_samples': cfg['mcs'],
            'subsample': 0.85, 'subsample_freq': 1, 'colsample_bytree': 0.72,
            'reg_alpha': 1.8, 'reg_lambda': 7.5, 'n_jobs': 8, 'verbose': -1,
        }
        te_l_cv, te_c_cv = np.zeros(rm_te.sum()), np.zeros(rm_te.sum())
        it_l, it_c = [], []
        n_sd = cfg['n_sd']
        for f in range(N_FOLDS):
            tr_m, va_m = (folds != f) & rm_tr, (folds == f) & rm_tr
            Xtr = get_M(S3_base, fold_rep[f], tr_m, False)
            Xva = get_M(S3_base, fold_rep[f], va_m, False)
            Xte = get_M(S3_base, fold_rep[f], rm_te, True)
            yt, yv = y_tr[tr_m], y_tr[va_m]
            va_l_acc, te_l_acc = np.zeros(len(Xva)), np.zeros(len(Xte))
            va_c_acc, te_c_acc = np.zeros(len(Xva)), np.zeros(len(Xte))
            for s_i in range(n_sd):
                dl, dv = lgb.Dataset(Xtr, label=yt), lgb.Dataset(Xva, label=yv)
                bl = lgb.train({**p_lgb_r3, 'random_state': 10100 + 30 * s_i + f}, dl, num_boost_round=1200,
                               valid_sets=[dv], callbacks=[lgb.early_stopping(80, verbose=False)])
                it_l.append(bl.best_iteration)
                va_l_acc += bl.predict(Xva, num_iteration=bl.best_iteration) / n_sd
                te_l_acc += bl.predict(Xte, num_iteration=bl.best_iteration) / n_sd

                cb = CatBoostClassifier(iterations=1600, learning_rate=0.03, depth=cfg['cd'], l2_leaf_reg=cfg['cl2'],
                                        loss_function='Logloss', eval_metric='Logloss', task_type='GPU',
                                        random_seed=10200 + 30 * s_i + f, verbose=False)
                cb.fit(Xtr, yt, eval_set=(Xva, yv), early_stopping_rounds=100, verbose=False)
                it_c.append(cb.get_best_iteration())
                va_c_acc += cb.predict_proba(Xva)[:, 1] / n_sd
                te_c_acc += cb.predict_proba(Xte)[:, 1] / n_sd

            oof_s3_mlgb[va_m] = va_l_acc
            te_l_cv += te_l_acc / N_FOLDS
            oof_s3_mcat[va_m] = va_c_acc
            te_c_cv += te_c_acc / N_FOLDS

        Xft_tr = get_M(S3_base, full_rep, rm_tr, False)
        Xft_te = get_M(S3_base, full_rep, rm_te, True)
        te_l_ft, te_c_ft = np.zeros_like(te_l_cv), np.zeros_like(te_l_cv)
        for sd in [10501, 10502, 10503][:n_sd]:
            blf = lgb.train({**p_lgb_r3, 'random_state': sd}, lgb.Dataset(Xft_tr, label=y_tr[rm_tr]),
                            num_boost_round=max(int(np.mean(it_l) * 1.12), 80))
            te_l_ft += blf.predict(Xft_te) / n_sd
            cbf = CatBoostClassifier(iterations=max(int(np.mean(it_c) * 1.12), 150), learning_rate=0.03, depth=cfg['cd'], l2_leaf_reg=cfg['cl2'],
                                     loss_function='Logloss', task_type='GPU', random_seed=sd, verbose=False)
            cbf.fit(Xft_tr, y_tr[rm_tr], verbose=False)
            te_c_ft += cbf.predict_proba(Xft_te)[:, 1] / n_sd

        te_s3_mlgb[rm_te] = 0.5 * te_l_cv + 0.5 * te_l_ft
        te_s3_mcat[rm_te] = 0.5 * te_c_cv + 0.5 * te_c_ft

    for nm, oo, tt in [
        ('s3_v6_pt_lgb', oof_s3_lgb, te_s3_lgb), ('s3_v6_pt_cat', oof_s3_cat, te_s3_cat), ('s3_v6_pt_xgb', oof_s3_xgb, te_s3_xgb),
        ('s3_v6_moe_lgb', oof_s3_mlgb, te_s3_mlgb), ('s3_v6_moe_cat', oof_s3_mcat, te_s3_mcat),
    ]:
        print(f"  GLOBAL {nm:13s}: PR={average_precision_score(y_tr, oo):.8f} | ROC={roc_auc_score(y_tr, oo):.10f}", flush=True)
        np.save(f"{OUT_DIR}/oof_{nm}.npy", oo)
        np.save(f"{OUT_DIR}/test_{nm}.npy", tt)

    print(f"Completed all v6 Stage-2/3 PT + MoE Specialists in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
