import os
import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import logit, expit
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from validation import assign_time_folds, evaluate_predictions, CANDIDATE_TYPES, N_FOLDS
from reputation_v4 import compute_nested_reputation_v4
from make_submission import create_and_verify_submission

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"
SUB_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\submissions"
ROOT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib"


def safe_logit(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    return logit(np.clip(p, eps, 1.0 - eps)).astype(np.float32)


def unweight_spw(p: np.ndarray, spw: float) -> np.ndarray:
    return expit(logit(np.clip(p, 1e-7, 1.0 - 1e-7)) - np.log(spw))


def _window_sum_and_loo_max(keys: np.ndarray, accts: np.ndarray, steps: np.ndarray,
                            vals: np.ndarray, w_left: int, w_right: int):
    low_keys = accts * 10000 + (steps - w_left)
    high_keys = accts * 10000 + (steps + w_right)
    L = np.searchsorted(keys, low_keys, side='left')
    R = np.searchsorted(keys, high_keys, side='right')

    cs = np.empty(len(vals) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(vals, out=cs[1:])

    cnt_other = np.maximum((R - L) - 1, 0).astype(np.float32)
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

    return cnt_other, sum_other, max_other


def _unified_account_indep_windows(origs: np.ndarray, dests: np.ndarray, steps: np.ndarray,
                                   p_vec: np.ndarray, hung_prev: np.ndarray, hung_next: np.ndarray):
    """
    Builds a UNIFIED account timeline (`nameOrig == a OR nameDest == a`) so mule accounts
    that alternate between receiving (`dest`) and sending (`orig`) share fraud beliefs across roles!
    Excludes BOTH `self_rid` AND 1-hop `partner_rid` (`hung_prev` / `hung_next`) so we strictly
    measure *independent* nearby suspicious activity on `orig` and on `dest`!
    """
    n = len(origs)
    rids = np.arange(n, dtype=np.int32)

    ev_acct = np.concatenate([origs, dests]).astype(np.int64)
    ev_step = np.concatenate([steps, steps]).astype(np.int64)
    ev_rid = np.concatenate([rids, rids])
    ev_p = np.concatenate([p_vec, p_vec]).astype(np.float32)

    # Keep meaningful non-trivial belief events (`ev_p > 0.002`) for sub-second exact windowing!
    keep = ev_p > 0.002
    ev_acct = ev_acct[keep]
    ev_step = ev_step[keep]
    ev_rid = ev_rid[keep]
    ev_p = ev_p[keep]

    order = np.lexsort((ev_step, ev_acct))
    ea = ev_acct[order]
    es = ev_step[order]
    er = ev_rid[order]
    ep = ev_p[order]
    ekeys = ea * 10000 + es

    def query_acct_vec(q_accts: np.ndarray, w_half: int):
        L = np.searchsorted(ekeys, q_accts * 10000 + (steps - w_half), side='left')
        R = np.searchsorted(ekeys, q_accts * 10000 + (steps + w_half), side='right')
        out_max = np.zeros(n, dtype=np.float32)
        out_sum = np.zeros(n, dtype=np.float32)
        has_any = np.flatnonzero(R > L)
        for i in has_any:
            l_i, r_i = L[i], R[i]
            p_prev, p_next = hung_prev[i], hung_next[i]
            mx = 0.0
            sm = 0.0
            for k in range(l_i, r_i):
                rk = er[k]
                if rk != i and rk != p_prev and rk != p_next:
                    vk = ep[k]
                    sm += vk
                    if vk > mx:
                        mx = vk
            out_max[i] = mx
            out_sum[i] = sm
        return out_max, out_sum

    uo_w12_max, uo_w12_sum = query_acct_vec(origs, 12)
    ud_w12_max, ud_w12_sum = query_acct_vec(dests, 12)
    uo_w36_max, _ = query_acct_vec(origs, 36)
    ud_w36_max, _ = query_acct_vec(dests, 36)
    uo_w96_max, uo_w96_sum = query_acct_vec(origs, 96)
    ud_w96_max, ud_w96_sum = query_acct_vec(dests, 96)

    return (
        uo_w12_max, uo_w12_sum, ud_w12_max, ud_w12_sum,
        uo_w36_max, ud_w36_max, uo_w96_max, uo_w96_sum, ud_w96_max, ud_w96_sum
    )


def _compute_collision_competitor_p1(df_full: pd.DataFrame, links: pd.DataFrame, p_vec: np.ndarray):
    """
    For any incoming TRANSFER `i` matched to `out_r = hung_next_tx[i]`, computes the MAX `p_vec`
    among OTHER candidate incoming TRANSFERs into the same mule that could ALSO explain `out_r`!
    Directly resolves collision FPs like 149117 (where 126639 had p=0.999 on the same cash-out!).
    """
    n = len(df_full)
    steps = df_full['step'].values.astype(np.int64)
    amts = df_full['amount'].values.astype(np.float64)
    origs = df_full['nameOrig'].values.astype(np.int64)
    dests = df_full['nameDest'].values.astype(np.int64)
    t_arr = df_full['type'].values

    tr_mask = (t_arr == 'TRANSFER')
    co_tr_mask = (t_arr == 'TRANSFER') | (t_arr == 'CASH_OUT')

    tr_df = pd.DataFrame({
        'in_rid': np.flatnonzero(tr_mask),
        'in_step': steps[tr_mask],
        'in_amt': amts[tr_mask],
        'acct': dests[tr_mask],
        'in_p': p_vec[tr_mask],
    })
    out_df = pd.DataFrame({
        'out_rid': np.flatnonzero(co_tr_mask),
        'out_step': steps[co_tr_mask],
        'out_amt': amts[co_tr_mask],
        'acct': origs[co_tr_mask],
        'out_p': p_vec[co_tr_mask],
    })

    cand = tr_df.merge(out_df, on='acct', how='inner')
    dt = cand['out_step'] - cand['in_step']
    rat = cand['out_amt'] / cand['in_amt']
    cand = cand[(dt >= 0) & (dt <= 48) & (rat >= 0.84) & (rat <= 1.005)]

    # For each out_rid, find top-2 incoming p_vec!
    cand_s_in = cand.sort_values('in_p', ascending=False)
    top1_in = cand_s_in.drop_duplicates('out_rid')
    rem_in = cand_s_in.drop(index=top1_in.index)
    top2_in = rem_in.drop_duplicates('out_rid')

    t1_rid = pd.Series(top1_in['in_rid'].values, index=top1_in['out_rid'].values)
    t1_p = pd.Series(top1_in['in_p'].values, index=top1_in['out_rid'].values)
    t2_p = pd.Series(top2_in['in_p'].values, index=top2_in['out_rid'].values)

    comp_in_max_p = np.full(n, -1.0, dtype=np.float32)
    hn = links['hung_next_tx'].values
    valid = hn >= 0
    v_idx = np.flatnonzero(valid)
    v_out = hn[v_idx]
    best_r = pd.Series(v_out).map(t1_rid).fillna(-1).values
    p1_v = pd.Series(v_out).map(t1_p).fillna(0.0).values
    p2_v = pd.Series(v_out).map(t2_p).fillna(0.0).values
    comp_in_max_p[v_idx] = np.where(best_r == v_idx, p2_v, p1_v).astype(np.float32)
    return comp_in_max_p


def build_s2_v4_features(df_full: pd.DataFrame, X_v4_base: pd.DataFrame, links: pd.DataFrame,
                         p_dict_all: dict[str, np.ndarray], p1_cal: np.ndarray,
                         p1_spw: np.ndarray, p1_nn: np.ndarray) -> np.ndarray:
    n = len(df_full)
    m_names = sorted(p_dict_all.keys())
    P_mat = np.column_stack([p_dict_all[m] for m in m_names])
    L_mat = safe_logit(P_mat)

    p_std = P_mat.std(axis=1).astype(np.float32)
    p_max = P_mat.max(axis=1).astype(np.float32)
    p_min = P_mat.min(axis=1).astype(np.float32)
    l_std = L_mat.std(axis=1).astype(np.float32)
    l_max = L_mat.max(axis=1).astype(np.float32)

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

    h_up_logit = np.where(hp >= 0, safe_logit(np.maximum(h_up_p1, 0.0)), -16.0).astype(np.float32)
    h_dn_logit = np.where(hn >= 0, safe_logit(np.maximum(h_dn_p1, 0.0)), -16.0).astype(np.float32)

    chain_max_p1 = p1_cal.astype(np.float32).copy()
    chain_root_p1 = p1_cal.astype(np.float32).copy()
    chain_sink_p1 = p1_cal.astype(np.float32).copy()
    chain_max_nn = p1_nn.astype(np.float32).copy()

    cur_f = hn.copy()
    for _ in range(5):
        v = cur_f >= 0
        if not np.any(v):
            break
        vt = cur_f[v]
        chain_max_p1[v] = np.maximum(chain_max_p1[v], p1_cal[vt].astype(np.float32))
        chain_max_nn[v] = np.maximum(chain_max_nn[v], p1_nn[vt].astype(np.float32))
        chain_sink_p1[v] = p1_cal[vt].astype(np.float32)
        cur_f[v] = hn[vt]

    cur_b = hp.copy()
    for _ in range(5):
        v = cur_b >= 0
        if not np.any(v):
            break
        vs = cur_b[v]
        chain_max_p1[v] = np.maximum(chain_max_p1[v], p1_cal[vs].astype(np.float32))
        chain_max_nn[v] = np.maximum(chain_max_nn[v], p1_nn[vs].astype(np.float32))
        chain_root_p1[v] = p1_cal[vs].astype(np.float32)
        cur_b[v] = hp[vs]

    steps = df_full['step'].values.astype(np.int64)
    origs = df_full['nameOrig'].values.astype(np.int64)
    dests = df_full['nameDest'].values.astype(np.int64)

    # Role-specific LOO windows
    order_o = np.lexsort((steps, origs))
    inv_o = np.empty(n, dtype=np.int32)
    inv_o[order_o] = np.arange(n, dtype=np.int32)
    o_accts, o_steps = origs[order_o], steps[order_o]
    o_keys = o_accts * 10000 + o_steps
    p1_o = p1_cal[order_o]

    _, o_w1_sum, o_w1_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, p1_o, 1, 1)
    _, o_w3_sum, o_w3_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, p1_o, 3, 3)
    _, o_w6_sum, o_w6_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, p1_o, 6, 6)
    _, o_w24_sum, o_w24_max = _window_sum_and_loo_max(o_keys, o_accts, o_steps, p1_o, 24, 24)

    order_d = np.lexsort((steps, dests))
    inv_d = np.empty(n, dtype=np.int32)
    inv_d[order_d] = np.arange(n, dtype=np.int32)
    d_accts, d_steps = dests[order_d], steps[order_d]
    d_keys = d_accts * 10000 + d_steps
    p1_d = p1_cal[order_d]

    _, d_w6_sum, d_w6_max = _window_sum_and_loo_max(d_keys, d_accts, d_steps, p1_d, 6, 6)
    _, d_w24_sum, d_w24_max = _window_sum_and_loo_max(d_keys, d_accts, d_steps, p1_d, 24, 24)

    # UNIFIED Account Timeline Independent Windows (fixes role-alternating mule blindness!)
    (
        uo_w12_max, uo_w12_sum, ud_w12_max, ud_w12_sum,
        uo_w36_max, ud_w36_max, uo_w96_max, uo_w96_sum, ud_w96_max, ud_w96_sum
    ) = _unified_account_indep_windows(origs, dests, steps, p1_cal, hp, hn)

    # Collision competitor p1 (fixes FP 149117!)
    comp_in_max_p1 = _compute_collision_competitor_p1(df_full, links, p1_cal)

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
        'nn_minus_cal_logit': (safe_logit(p1_nn) - safe_logit(p1_cal)).astype(np.float32),
        'p1_std': p_std,
        'p1_range': (p_max - p_min).astype(np.float32),
        'p1_max': p_max,
        'p1_min': p_min,
        'l1_std': l_std,
        'l1_max': l_max,

        'h_up_p1': h_up_p1,
        'h_dn_p1': h_dn_p1,
        'b_up_p1': b_up_p1,
        'b_dn_p1': b_dn_p1,
        'h_up_spw': h_up_spw,
        'h_dn_spw': h_dn_spw,
        'h_up_nn': h_up_nn,
        'h_dn_nn': h_dn_nn,
        'h_up_logit': h_up_logit,
        'h_dn_logit': h_dn_logit,
        'chain_max_p1': chain_max_p1,
        'chain_root_p1': chain_root_p1,
        'chain_sink_p1': chain_sink_p1,
        'chain_max_nn': chain_max_nn,
        'joint_pt_up_prod': np.where(h_up_p1 >= 0, p1_cal * h_up_p1, -1.0).astype(np.float32),
        'joint_pt_dn_prod': np.where(h_dn_p1 >= 0, p1_cal * h_dn_p1, -1.0).astype(np.float32),
        'comp_in_max_p1': comp_in_max_p1,
        'dn_minus_comp_in_p1': np.where((h_dn_p1 >= 0) & (comp_in_max_p1 >= 0), h_dn_p1 - comp_in_max_p1, 0.0).astype(np.float32),

        'o_w1_p1_sum': o_w1_sum[inv_o],
        'o_w1_p1_max': o_w1_max[inv_o],
        'o_w3_p1_sum': o_w3_sum[inv_o],
        'o_w3_p1_max': o_w3_max[inv_o],
        'o_w6_p1_sum': o_w6_sum[inv_o],
        'o_w6_p1_max': o_w6_max[inv_o],
        'o_w24_p1_sum': o_w24_sum[inv_o],
        'o_w24_p1_max': o_w24_max[inv_o],
        'd_w6_p1_sum': d_w6_sum[inv_d],
        'd_w6_p1_max': d_w6_max[inv_d],
        'd_w24_p1_sum': d_w24_sum[inv_d],
        'd_w24_p1_max': d_w24_max[inv_d],

        'uo_w12_indep_max': uo_w12_max,
        'uo_w12_indep_sum': uo_w12_sum,
        'ud_w12_indep_max': ud_w12_max,
        'ud_w12_indep_sum': ud_w12_sum,
        'uo_w36_indep_max': uo_w36_max,
        'ud_w36_indep_max': ud_w36_max,
        'uo_w96_indep_max': uo_w96_max,
        'uo_w96_indep_sum': uo_w96_sum,
        'ud_w96_indep_max': ud_w96_max,
        'ud_w96_indep_sum': ud_w96_sum,
    })

    ctx_cols = [
        'type_id', 'modality', 'amount', 'log_amt', 'is_micro_12', 'is_deadzone_12_55',
        'in_burst_deadzone_12_52', 'pay_dist_from_deadzone',
        'dist_sim_start', 'dist_sim_end',
        'orig_n_total', 'dest_n_total', 'orig_is_ephem_le6', 'dest_is_ephem_le6', 'dest_is_sink1',
        'pair_undir_cnt', 'pair_undir_span', 'is_new_pair_24h', 'dt_nearest_pair',
        'orig_type_loyalty_loo', 'orig_mod_loyalty_loo', 'loyalty_broken_strict',
        'orig_clean_cash_agents', 'orig_cash_agent_conc',
        'amt_to_clean_med', 'amt_to_clean_mod_med', 'amt_to_clean_mod_max_loo',
        'amt_to_ot_loo_max', 'amt_to_cot_med', 'amt_to_cot_max_loo', 'log_amt_z_cot_loo',
        'orig_hour_circ_dist', 'orig_min_dist_clean_h', 'type_min_dist_clean_h',
        'hour_gap_log_pval', 'type_hour_gap_log_pval', 'clean_h_pm1_frac',
        'dest_w24_pt_cnt', 'orig_w24_pt_cnt', 'ato_solo_score', 'smooth_ato_logodds_proxy',
        'w0_orig_pay', 'w3_orig_m12', 'w6_orig_m12', 'pay_w4_min_amt', 'pay_w4_max_min_ratio',
        'w12_orig_ntr', 'w24_orig_nco', 'w24_orig_ncand', 'tr_cadence_w1_over_w12', 'w12_ntr_cv', 'w6_np_drain_to_clean_med',
        'hung_fwd_ratio', 'hung_fwd_dt', 'hung_fwd_bn', 'hung_bwd_ratio', 'hung_bwd_dt', 'hung_bwd_bn',
        'pt_competing_in_cnt', 'pt_competing_out_cnt', 'pt_out_is_structuring', 'hung_disagrees_greedy',
        'orig_split_flow_ratio_w12', 'dest_split_flow_ratio_w12',
        'orig_loeo_pure_mule_cnt', 'dest_loeo_pure_mule_cnt', 'orig_loeo_mule_eps', 'dest_loeo_mule_eps',
        'chain_loeo_max_mule_eps', 'is_1hop_clean_dest_past_victim', 'chain_total_hops',
        'up_amt_cm_med', 'up_w12_ntr', 'up_min_hdist', 'dn_is_new_pair', 'dn_loy_broken',
    ]
    for c in ctx_cols:
        s2[c] = X_v4_base[c].values.astype(np.float32)

    return pd.DataFrame(s2).to_numpy().astype(np.float32)


def build_round2_s3_features(S2_base: np.ndarray, df_full: pd.DataFrame, links: pd.DataFrame,
                             p2_cons: np.ndarray, p2_spw: np.ndarray) -> np.ndarray:
    """
    Round-2 Iterative Belief Propagation: propagates Stage-2 posterior `p2_cons` across
    the Hungarian chain + unified account windows to achieve complete chain consistency!
    """
    hn = links['hung_next_tx'].values
    hp = links['hung_prev_tx'].values
    origs = df_full['nameOrig'].values.astype(np.int64)
    dests = df_full['nameDest'].values.astype(np.int64)
    steps = df_full['step'].values.astype(np.int64)

    s2_up = np.where(hp >= 0, p2_cons[np.maximum(hp, 0)], -1.0).astype(np.float32)
    s2_dn = np.where(hn >= 0, p2_cons[np.maximum(hn, 0)], -1.0).astype(np.float32)
    s2_up_spw = np.where(hp >= 0, p2_spw[np.maximum(hp, 0)], -1.0).astype(np.float32)
    s2_dn_spw = np.where(hn >= 0, p2_spw[np.maximum(hn, 0)], -1.0).astype(np.float32)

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

    (
        uo2_w12, _, ud2_w12, _, uo2_w36, ud2_w36, uo2_w96, _, ud2_w96, _
    ) = _unified_account_indep_windows(origs, dests, steps, p2_cons, hp, hn)

    comp2_in = _compute_collision_competitor_p1(df_full, links, p2_cons)

    r2_cols = np.column_stack([
        p2_cons.astype(np.float32),
        safe_logit(p2_cons),
        p2_spw.astype(np.float32),
        safe_logit(p2_spw),
        s2_up, s2_dn, s2_up_spw, s2_dn_spw,
        np.where(hp >= 0, safe_logit(np.maximum(s2_up, 0.0)), -16.0).astype(np.float32),
        np.where(hn >= 0, safe_logit(np.maximum(s2_dn, 0.0)), -16.0).astype(np.float32),
        s2_chain_max,
        comp2_in,
        uo2_w12, ud2_w12, uo2_w36, ud2_w36, uo2_w96, ud2_w96,
    ])
    return np.hstack([S2_base, r2_cols])


def main():
    t0 = time.time()
    train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    n_tr = len(train_pd)
    n_te = len(test_pd)
    full_pd = pd.concat([
        train_pd[['step', 'type', 'amount', 'nameOrig', 'nameDest']],
        test_pd[['step', 'type', 'amount', 'nameOrig', 'nameDest']]
    ], ignore_index=True)

    X_v4_base = pl.read_parquet(f"{DATA_DIR}/features_v4_base.parquet").to_pandas()
    links = pl.read_parquet(f"{DATA_DIR}/graph_links_v4.parquet").to_pandas()

    folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
    cand_tr = train_pd['type'].isin(CANDIDATE_TYPES).values
    cand_te = test_pd['type'].isin(CANDIDATE_TYPES).values
    y_tr = train_pd['isFraud'].values

    # Load ALL 20 Strictly Out-Of-Fold Stage-1 Models (v4 + v3 + v2 across 4 families!)
    s1_names = [
        'lgb_v4_uni', 'lgb_v4_spec', 'lgb_v4_spw',
        'cat_v4_uni', 'cat_v4_spec', 'cat_v4_spw',
        'xgb_v4_uni', 'xgb_v4_spec',
        'nn_v4_cal',  'nn_v4_spw',
        'lgb_v3_uni', 'lgb_v3_spec', 'lgb_v3_spw',
        'cat_v3_uni', 'cat_v3_spec', 'cat_v3_spw',
        'lgb_v2_spec', 'cat_v2_spec', 'xgb_v2_spec', 'nn_v2',
    ]
    oof_s1, test_s1, p_dict_all = {}, {}, {}
    print("=== ALL 20 STRICTLY OOF STAGE-1 MODELS (v4 + v3 + v2) ===", flush=True)
    for m in s1_names:
        o = np.load(f"{OUT_DIR}/oof_{m}.npy")
        t = np.load(f"{OUT_DIR}/test_{m}.npy")
        o[~cand_tr] = 0.0
        t[~cand_te] = 0.0
        oof_s1[m] = o
        test_s1[m] = t
        p_dict_all[m] = np.concatenate([o, t])
        f4 = folds == 4
        print(f"  {m:14s}: OOF PR={average_precision_score(y_tr, o):.8f} | ROC={roc_auc_score(y_tr, o):.10f} || F4 PR={average_precision_score(y_tr[f4], o[f4]):.8f} | F4 ROC={roc_auc_score(y_tr[f4], o[f4]):.10f}", flush=True)

    # Strictly OOF Stage-1 Calibrated Consensus (`p1_cal`), Tail Consensus (`p1_spw`), and Smooth NN (`p1_nn`)!
    cal_keys = [
        'lgb_v4_uni', 'lgb_v4_spec', 'cat_v4_uni', 'cat_v4_spec',
        'xgb_v4_uni', 'xgb_v4_spec', 'nn_v4_cal',
        'lgb_v3_spec', 'cat_v3_spec', 'cat_v3_uni', 'xgb_v2_spec', 'nn_v2'
    ]
    O_cal = np.column_stack([oof_s1[k] for k in cal_keys])
    T_cal = np.column_stack([test_s1[k] for k in cal_keys])
    LO_cal = safe_logit(O_cal)
    LT_cal = safe_logit(T_cal)

    oof_p1_cal = np.zeros(n_tr, dtype=np.float64)
    te_p1_cal = np.zeros(n_te, dtype=np.float64)

    for t_name in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
        t_tr_m = (train_pd['type'].values == t_name)
        t_te_m = (test_pd['type'].values == t_name)
        for f in range(N_FOLDS):
            tr_c = (folds != f) & t_tr_m
            va_c = (folds == f) & t_tr_m
            yt = y_tr[tr_c]
            Om, LOm = O_cal[tr_c], LO_cal[tr_c]

            def obj_p1(v):
                w = np.maximum(v[:-1], 0.0)
                s = np.sum(w)
                if s <= 1e-12:
                    return 1e9
                w /= s
                a = np.clip(v[-1], 0.0, 1.0)
                p = a * (Om @ w) + (1.0 - a) * expit(LOm @ w)
                l2 = 0.25 * np.sum((w - 1.0 / len(w)) ** 2)
                return 10000.0 * log_loss(yt, np.clip(p, 1e-7, 1.0 - 1e-7)) + l2

            w0 = np.append(np.ones(len(cal_keys)) / len(cal_keys), 0.65)
            res = minimize(obj_p1, w0, method='L-BFGS-B', bounds=[(0.0, 1.0)] * len(w0), options={'ftol': 1e-12, 'maxiter': 300})
            w = np.maximum(res.x[:-1], 0.0)
            w /= np.sum(w)
            a = np.clip(res.x[-1], 0.0, 1.0)
            oof_p1_cal[va_c] = a * (O_cal[va_c] @ w) + (1.0 - a) * expit(LO_cal[va_c] @ w)
            te_p1_cal[t_te_m] += (a * (T_cal[t_te_m] @ w) + (1.0 - a) * expit(LT_cal[t_te_m] @ w)) / N_FOLDS

    oof_p1_spw = 0.30 * oof_s1['cat_v4_spw'] + 0.25 * oof_s1['lgb_v4_spw'] + 0.20 * oof_s1['nn_v4_spw'] + 0.15 * oof_s1['cat_v3_spw'] + 0.10 * oof_s1['lgb_v3_spw']
    te_p1_spw = 0.30 * test_s1['cat_v4_spw'] + 0.25 * test_s1['lgb_v4_spw'] + 0.20 * test_s1['nn_v4_spw'] + 0.15 * test_s1['cat_v3_spw'] + 0.10 * test_s1['lgb_v3_spw']

    oof_p1_nn = 0.55 * oof_s1['nn_v4_cal'] + 0.30 * oof_s1['nn_v4_spw'] + 0.15 * oof_s1['nn_v2']
    te_p1_nn = 0.55 * test_s1['nn_v4_cal'] + 0.30 * test_s1['nn_v4_spw'] + 0.15 * test_s1['nn_v2']

    evaluate_predictions(train_pd, oof_p1_cal, folds, label="v4 Stage-1 Multi-Family Consensus (20 Models)")

    # Build Round-1 Stage-2 Unified-Account + Collision-Aware Belief Matrix!
    print("\nBuilding Round-1 Stage-2 Unified-Account Belief Matrix...", flush=True)
    S2_base = build_s2_v4_features(
        full_pd, X_v4_base, links, p_dict_all,
        np.concatenate([oof_p1_cal, te_p1_cal]),
        np.concatenate([oof_p1_spw, te_p1_spw]),
        np.concatenate([oof_p1_nn, te_p1_nn]),
    )

    full_origs = full_pd['nameOrig'].values.astype(np.int64)
    full_dests = full_pd['nameDest'].values.astype(np.int64)
    full_steps = full_pd['step'].values.astype(np.int64)
    type_ids_all = X_v4_base['type_id'].values.astype(np.int8)
    is_np_all = X_v4_base['is_new_pair_24h'].values.astype(np.int32)

    fold_rep = {
        f: compute_nested_reputation_v4(full_origs, full_dests, full_steps, type_ids_all, is_np_all, links, y_tr, folds, outer_val_fold=f)
        for f in range(N_FOLDS)
    }
    full_rep = compute_nested_reputation_v4(full_origs, full_dests, full_steps, type_ids_all, is_np_all, links, y_tr, folds, outer_val_fold=None)

    def get_M(base_mat, rep_m, mask_b, is_test=False):
        if not is_test:
            return np.hstack([base_mat[:n_tr][mask_b], rep_m[:n_tr][mask_b]])
        else:
            return np.hstack([base_mat[n_tr:][mask_b], rep_m[n_tr:][mask_b]])

    # =========================================================================
    # ROUND 1 STAGE-2: 5 Diverse Meta-Models (LGB_Cal, LGB_SPW, Cat_Cal, Cat_SPW, XGB_Cal)
    # =========================================================================
    oof_s2_lgb, te_s2_lgb_cv, te_s2_lgb_ft = np.zeros(n_tr), np.zeros(n_te), np.zeros(n_te)
    oof_s2_lgb_spw, te_s2_lgb_spw_cv, te_s2_lgb_spw_ft = np.zeros(n_tr), np.zeros(n_te), np.zeros(n_te)
    oof_s2_cat, te_s2_cat_cv, te_s2_cat_ft = np.zeros(n_tr), np.zeros(n_te), np.zeros(n_te)
    oof_s2_cat_spw, te_s2_cat_spw_cv, te_s2_cat_spw_ft = np.zeros(n_tr), np.zeros(n_te), np.zeros(n_te)
    oof_s2_xgb, te_s2_xgb_cv, te_s2_xgb_ft = np.zeros(n_tr), np.zeros(n_te), np.zeros(n_te)

    it_l1, it_l2, it_c1, it_c2, it_x1 = [], [], [], [], []
    p_s2_lgb = {
        'objective': 'binary', 'metric': 'binary_logloss', 'learning_rate': 0.02,
        'num_leaves': 31, 'max_depth': 6, 'min_child_samples': 35,
        'subsample': 0.85, 'subsample_freq': 1, 'colsample_bytree': 0.72,
        'reg_alpha': 1.5, 'reg_lambda': 5.0, 'n_jobs': -1, 'random_state': 4001, 'verbose': -1,
    }
    p_s2_lgb_spw = {**p_s2_lgb, 'scale_pos_weight': 8.0, 'min_child_samples': 22, 'random_state': 4002}
    p_s2_xgb = {
        'objective': 'binary:logistic', 'eval_metric': 'logloss', 'tree_method': 'hist',
        'nthread': -1, 'learning_rate': 0.025, 'max_depth': 5, 'min_child_weight': 6.0,
        'subsample': 0.85, 'colsample_bytree': 0.72, 'reg_alpha': 1.5, 'reg_lambda': 6.0, 'seed': 4003,
    }

    for f in range(N_FOLDS):
        tr_m = (folds != f) & cand_tr
        va_m = (folds == f) & cand_tr
        X_tr_f = get_M(S2_base, fold_rep[f], tr_m, False)
        X_va_f = get_M(S2_base, fold_rep[f], va_m, False)
        X_te_f = get_M(S2_base, fold_rep[f], cand_te, True)

        dtr = lgb.Dataset(X_tr_f, label=y_tr[tr_m])
        dva = lgb.Dataset(X_va_f, label=y_tr[va_m], reference=dtr)
        b1 = lgb.train(p_s2_lgb, dtr, num_boost_round=1500, valid_sets=[dva], callbacks=[lgb.early_stopping(80, verbose=False)])
        it_l1.append(b1.best_iteration)
        oof_s2_lgb[va_m] = b1.predict(X_va_f, num_iteration=b1.best_iteration)
        te_s2_lgb_cv[cand_te] += b1.predict(X_te_f, num_iteration=b1.best_iteration) / N_FOLDS

        dtr2 = lgb.Dataset(X_tr_f, label=y_tr[tr_m])
        dva2 = lgb.Dataset(X_va_f, label=y_tr[va_m], reference=dtr2)
        b2 = lgb.train(p_s2_lgb_spw, dtr2, num_boost_round=1500, valid_sets=[dva2], callbacks=[lgb.early_stopping(80, verbose=False)])
        it_l2.append(b2.best_iteration)
        oof_s2_lgb_spw[va_m] = unweight_spw(b2.predict(X_va_f, num_iteration=b2.best_iteration), 8.0)
        te_s2_lgb_spw_cv[cand_te] += unweight_spw(b2.predict(X_te_f, num_iteration=b2.best_iteration), 8.0) / N_FOLDS

        c1 = CatBoostClassifier(iterations=2000, learning_rate=0.03, depth=6, l2_leaf_reg=8.0,
                                loss_function='Logloss', eval_metric='Logloss', task_type='GPU', random_seed=4100 + f, verbose=False)
        c1.fit(X_tr_f, y_tr[tr_m], eval_set=(X_va_f, y_tr[va_m]), early_stopping_rounds=100, verbose=False)
        it_c1.append(c1.get_best_iteration())
        oof_s2_cat[va_m] = c1.predict_proba(X_va_f)[:, 1]
        te_s2_cat_cv[cand_te] += c1.predict_proba(X_te_f)[:, 1] / N_FOLDS

        c2 = CatBoostClassifier(iterations=2000, learning_rate=0.03, depth=7, l2_leaf_reg=10.0, scale_pos_weight=8.0,
                                loss_function='Logloss', eval_metric='Logloss', task_type='GPU', random_seed=4200 + f, verbose=False)
        c2.fit(X_tr_f, y_tr[tr_m], eval_set=(X_va_f, y_tr[va_m]), early_stopping_rounds=100, verbose=False)
        it_c2.append(c2.get_best_iteration())
        oof_s2_cat_spw[va_m] = unweight_spw(c2.predict_proba(X_va_f)[:, 1], 8.0)
        te_s2_cat_spw_cv[cand_te] += unweight_spw(c2.predict_proba(X_te_f)[:, 1], 8.0) / N_FOLDS

        dx_tr = xgb.DMatrix(X_tr_f, label=y_tr[tr_m])
        dx_va = xgb.DMatrix(X_va_f, label=y_tr[va_m])
        dx_te = xgb.DMatrix(X_te_f)
        bx = xgb.train(p_s2_xgb, dx_tr, num_boost_round=1500, evals=[(dx_va, 'val')], early_stopping_rounds=80, verbose_eval=False)
        it_x1.append(bx.best_iteration + 1)
        oof_s2_xgb[va_m] = bx.predict(dx_va, iteration_range=(0, bx.best_iteration + 1))
        te_s2_xgb_cv[cand_te] += bx.predict(dx_te, iteration_range=(0, bx.best_iteration + 1)) / N_FOLDS

    X_ft_tr = get_M(S2_base, full_rep, cand_tr, False)
    X_ft_te = get_M(S2_base, full_rep, cand_te, True)
    dx_ft_tr = xgb.DMatrix(X_ft_tr, label=y_tr[cand_tr])
    dx_ft_te = xgb.DMatrix(X_ft_te)

    for sd in [4701, 4702]:
        bf1 = lgb.train({**p_s2_lgb, 'random_state': sd}, lgb.Dataset(X_ft_tr, label=y_tr[cand_tr]), num_boost_round=max(int(np.mean(it_l1) * 1.12), 200))
        te_s2_lgb_ft[cand_te] += bf1.predict(X_ft_te) / 2.0

        bf2 = lgb.train({**p_s2_lgb_spw, 'random_state': sd + 10}, lgb.Dataset(X_ft_tr, label=y_tr[cand_tr]), num_boost_round=max(int(np.mean(it_l2) * 1.12), 200))
        te_s2_lgb_spw_ft[cand_te] += unweight_spw(bf2.predict(X_ft_te), 8.0) / 2.0

        cf1 = CatBoostClassifier(iterations=max(int(np.mean(it_c1) * 1.12), 300), learning_rate=0.03, depth=6, l2_leaf_reg=8.0,
                                 loss_function='Logloss', task_type='GPU', random_seed=sd + 20, verbose=False)
        cf1.fit(X_ft_tr, y_tr[cand_tr], verbose=False)
        te_s2_cat_ft[cand_te] += cf1.predict_proba(X_ft_te)[:, 1] / 2.0

        cf2 = CatBoostClassifier(iterations=max(int(np.mean(it_c2) * 1.12), 300), learning_rate=0.03, depth=7, l2_leaf_reg=10.0, scale_pos_weight=8.0,
                                 loss_function='Logloss', task_type='GPU', random_seed=sd + 30, verbose=False)
        cf2.fit(X_ft_tr, y_tr[cand_tr], verbose=False)
        te_s2_cat_spw_ft[cand_te] += unweight_spw(cf2.predict_proba(X_ft_te)[:, 1], 8.0) / 2.0

        bxf = xgb.train({**p_s2_xgb, 'seed': sd + 40}, dx_ft_tr, num_boost_round=max(int(np.mean(it_x1) * 1.12), 200))
        te_s2_xgb_ft[cand_te] += bxf.predict(dx_ft_te) / 2.0

    te_s2_lgb = 0.5 * te_s2_lgb_cv + 0.5 * te_s2_lgb_ft
    te_s2_lgb_spw = 0.5 * te_s2_lgb_spw_cv + 0.5 * te_s2_lgb_spw_ft
    te_s2_cat = 0.5 * te_s2_cat_cv + 0.5 * te_s2_cat_ft
    te_s2_cat_spw = 0.5 * te_s2_cat_spw_cv + 0.5 * te_s2_cat_spw_ft
    te_s2_xgb = 0.5 * te_s2_xgb_cv + 0.5 * te_s2_xgb_ft

    for lbl_s, vec_s in [
        ("v4 Round-1 S2 LGB Cal", oof_s2_lgb),
        ("v4 Round-1 S2 LGB SPW", oof_s2_lgb_spw),
        ("v4 Round-1 S2 Cat Cal", oof_s2_cat),
        ("v4 Round-1 S2 Cat SPW", oof_s2_cat_spw),
        ("v4 Round-1 S2 XGB Cal", oof_s2_xgb),
    ]:
        print(f"  {lbl_s:24s}: OOF PR={average_precision_score(y_tr, vec_s):.8f} | ROC={roc_auc_score(y_tr, vec_s):.10f}", flush=True)

    # =========================================================================
    # ROUND 2 STAGE-3: Iterative Chain Belief Consistency Pass (`S2 -> S3`)!
    # =========================================================================
    print("\nRunning Round-2 Stage-3 Iterative Chain Belief Propagation...", flush=True)
    oof_p2_cons = 0.35 * oof_s2_cat + 0.35 * oof_s2_lgb + 0.30 * oof_s2_xgb
    te_p2_cons = 0.35 * te_s2_cat + 0.35 * te_s2_lgb + 0.30 * te_s2_xgb
    oof_p2_spw = 0.50 * oof_s2_cat_spw + 0.50 * oof_s2_lgb_spw
    te_p2_spw = 0.50 * te_s2_cat_spw + 0.50 * te_s2_lgb_spw

    S3_base = build_round2_s3_features(
        S2_base, full_pd, links,
        np.concatenate([oof_p2_cons, te_p2_cons]),
        np.concatenate([oof_p2_spw, te_p2_spw]),
    )

    oof_s3_lgb, te_s3_lgb_cv, te_s3_lgb_ft = np.zeros(n_tr), np.zeros(n_te), np.zeros(n_te)
    oof_s3_cat, te_s3_cat_cv, te_s3_cat_ft = np.zeros(n_tr), np.zeros(n_te), np.zeros(n_te)
    it_s3_l, it_s3_c = [], []

    for f in range(N_FOLDS):
        tr_m = (folds != f) & cand_tr
        va_m = (folds == f) & cand_tr
        X3_tr = get_M(S3_base, fold_rep[f], tr_m, False)
        X3_va = get_M(S3_base, fold_rep[f], va_m, False)
        X3_te = get_M(S3_base, fold_rep[f], cand_te, True)

        d3_tr = lgb.Dataset(X3_tr, label=y_tr[tr_m])
        d3_va = lgb.Dataset(X3_va, label=y_tr[va_m], reference=d3_tr)
        b3 = lgb.train({**p_s2_lgb, 'reg_lambda': 7.0, 'random_state': 5100 + f}, d3_tr, num_boost_round=1200, valid_sets=[d3_va], callbacks=[lgb.early_stopping(80, verbose=False)])
        it_s3_l.append(b3.best_iteration)
        oof_s3_lgb[va_m] = b3.predict(X3_va, num_iteration=b3.best_iteration)
        te_s3_lgb_cv[cand_te] += b3.predict(X3_te, num_iteration=b3.best_iteration) / N_FOLDS

        c3 = CatBoostClassifier(iterations=1800, learning_rate=0.03, depth=6, l2_leaf_reg=10.0,
                                loss_function='Logloss', eval_metric='Logloss', task_type='GPU', random_seed=5200 + f, verbose=False)
        c3.fit(X3_tr, y_tr[tr_m], eval_set=(X3_va, y_tr[va_m]), early_stopping_rounds=100, verbose=False)
        it_s3_c.append(c3.get_best_iteration())
        oof_s3_cat[va_m] = c3.predict_proba(X3_va)[:, 1]
        te_s3_cat_cv[cand_te] += c3.predict_proba(X3_te)[:, 1] / N_FOLDS

    X3_ft_tr = get_M(S3_base, full_rep, cand_tr, False)
    X3_ft_te = get_M(S3_base, full_rep, cand_te, True)
    for sd in [5701, 5702]:
        b3f = lgb.train({**p_s2_lgb, 'reg_lambda': 7.0, 'random_state': sd}, lgb.Dataset(X3_ft_tr, label=y_tr[cand_tr]), num_boost_round=max(int(np.mean(it_s3_l) * 1.12), 200))
        te_s3_lgb_ft[cand_te] += b3f.predict(X3_ft_te) / 2.0

        c3f = CatBoostClassifier(iterations=max(int(np.mean(it_s3_c) * 1.12), 300), learning_rate=0.03, depth=6, l2_leaf_reg=10.0,
                                 loss_function='Logloss', task_type='GPU', random_seed=sd + 20, verbose=False)
        c3f.fit(X3_ft_tr, y_tr[cand_tr], verbose=False)
        te_s3_cat_ft[cand_te] += c3f.predict_proba(X3_ft_te)[:, 1] / 2.0

    te_s3_lgb = 0.5 * te_s3_lgb_cv + 0.5 * te_s3_lgb_ft
    te_s3_cat = 0.5 * te_s3_cat_cv + 0.5 * te_s3_cat_ft

    print(f"  v4 Round-2 S3 LGB       : OOF PR={average_precision_score(y_tr, oof_s3_lgb):.8f} | ROC={roc_auc_score(y_tr, oof_s3_lgb):.10f}", flush=True)
    print(f"  v4 Round-2 S3 CatBoost  : OOF PR={average_precision_score(y_tr, oof_s3_cat):.8f} | ROC={roc_auc_score(y_tr, oof_s3_cat):.10f}", flush=True)

    # Save S2/S3 pillars to disk for clean inspection & reproducibility
    np.save(f"{OUT_DIR}/oof_s2_v4_lgb.npy", oof_s2_lgb)
    np.save(f"{OUT_DIR}/test_s2_v4_lgb.npy", te_s2_lgb)
    np.save(f"{OUT_DIR}/oof_s2_v4_cat.npy", oof_s2_cat)
    np.save(f"{OUT_DIR}/test_s2_v4_cat.npy", te_s2_cat)
    np.save(f"{OUT_DIR}/oof_s2_v4_xgb.npy", oof_s2_xgb)
    np.save(f"{OUT_DIR}/test_s2_v4_xgb.npy", te_s2_xgb)
    np.save(f"{OUT_DIR}/oof_s3_v4_lgb.npy", oof_s3_lgb)
    np.save(f"{OUT_DIR}/test_s3_v4_lgb.npy", te_s3_lgb)
    np.save(f"{OUT_DIR}/oof_s3_v4_cat.npy", oof_s3_cat)
    np.save(f"{OUT_DIR}/test_s3_v4_cat.npy", te_s3_cat)

    # =========================================================================
    # 100% STRICTLY NESTED OUT-OF-FOLD FINAL ENSEMBLE OPTIMIZATION!
    # Every single input column below is 100% pure OOF on `va_c` (ZERO cross-fold stacking leak!).
    # =========================================================================
    pillars = [
        ('s3_v4_cat',   oof_s3_cat,             te_s3_cat),
        ('s3_v4_lgb',   oof_s3_lgb,             te_s3_lgb),
        ('s2_v4_cat',   oof_s2_cat,             te_s2_cat),
        ('s2_v4_lgb',   oof_s2_lgb,             te_s2_lgb),
        ('s2_v4_xgb',   oof_s2_xgb,             te_s2_xgb),
        ('s2_v4_cspw',  oof_s2_cat_spw,         te_s2_cat_spw),
        ('s2_v4_lspw',  oof_s2_lgb_spw,         te_s2_lgb_spw),
        ('cat_v4_spec', oof_s1['cat_v4_spec'],  test_s1['cat_v4_spec']),
        ('cat_v4_uni',  oof_s1['cat_v4_uni'],   test_s1['cat_v4_uni']),
        ('cat_v4_spw',  oof_s1['cat_v4_spw'],   test_s1['cat_v4_spw']),
        ('lgb_v4_spec', oof_s1['lgb_v4_spec'],  test_s1['lgb_v4_spec']),
        ('lgb_v4_uni',  oof_s1['lgb_v4_uni'],   test_s1['lgb_v4_uni']),
        ('xgb_v4_spec', oof_s1['xgb_v4_spec'],  test_s1['xgb_v4_spec']),
        ('xgb_v4_uni',  oof_s1['xgb_v4_uni'],   test_s1['xgb_v4_uni']),
        ('nn_v4_cal',   oof_s1['nn_v4_cal'],    test_s1['nn_v4_cal']),
        ('nn_v4_spw',   oof_s1['nn_v4_spw'],    test_s1['nn_v4_spw']),
        ('cat_v3_spec', oof_s1['cat_v3_spec'],  test_s1['cat_v3_spec']),
        ('lgb_v3_spec', oof_s1['lgb_v3_spec'],  test_s1['lgb_v3_spec']),
        ('xgb_v2_spec', oof_s1['xgb_v2_spec'],  test_s1['xgb_v2_spec']),
        ('nn_v2',       oof_s1['nn_v2'],        test_s1['nn_v2']),
    ]

    p_names = [x[0] for x in pillars]
    O_mat = np.column_stack([np.where(cand_tr, x[1], 0.0) for x in pillars])
    T_mat = np.column_stack([np.where(cand_te, x[2], 0.0) for x in pillars])
    LO_mat = safe_logit(O_mat)
    LT_mat = safe_logit(T_mat)

    oof_v4_nested = np.zeros(n_tr, dtype=np.float64)
    te_v4_nested = np.zeros(n_te, dtype=np.float64)

    # Smooth probability-space + logit-space + Smooth Tail Pairwise Surrogate!
    for t_name in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
        t_tr_m = (train_pd['type'].values == t_name)
        t_te_m = (test_pd['type'].values == t_name)
        alpha_bounds = (0.20, 0.60) if t_name == 'PAYMENT' else (0.55, 0.92)

        for f in range(N_FOLDS):
            tr_c = (folds != f) & t_tr_m
            va_c = (folds == f) & t_tr_m
            yt = y_tr[tr_c]
            Om, LOm = O_mat[tr_c], LO_mat[tr_c]

            # Preselect hard positives & hard negatives strictly inside `tr_c` for smooth differentiable ROC-AUC surrogate!
            mean_p_tr = Om.mean(axis=1)
            hard_pos_idx = np.flatnonzero((yt == 1) & (mean_p_tr < 0.85))
            hard_neg_idx = np.flatnonzero((yt == 0) & (mean_p_tr > 0.0005))
            if len(hard_neg_idx) > 600:
                # Keep top 600 hardest negatives for fast vectorized pairwise loss
                hard_neg_idx = hard_neg_idx[np.argsort(-mean_p_tr[hard_neg_idx])[:600]]

            def hybrid_loss(v):
                w = np.maximum(v[:-1], 0.0)
                s = np.sum(w)
                if s <= 1e-12:
                    return 1e9
                w /= s
                a = np.clip(v[-1], alpha_bounds[0], alpha_bounds[1])
                p = np.clip(a * (Om @ w) + (1.0 - a) * expit(LOm @ w), 1e-7, 1.0 - 1e-7)

                ll_term = 10000.0 * log_loss(yt, p)
                l2_pen = 0.65 * np.sum((w - 1.0 / len(w)) ** 2)

                # Smooth pairwise logistic ranking loss on hard tail pairs (directly minimizes 1 - ROC-AUC!)
                rank_term = 0.0
                if len(hard_pos_idx) > 0 and len(hard_neg_idx) > 0:
                    lp = logit(p[hard_pos_idx])[:, None]
                    ln = logit(p[hard_neg_idx])[None, :]
                    # softplus(1.0 - (lp - ln))
                    diff = 1.0 - (lp - ln)
                    rank_term = 25.0 * float(np.mean(np.logaddexp(0.0, np.clip(diff, -30.0, 30.0))))

                return ll_term + rank_term + l2_pen

            v0 = np.append(np.ones(len(p_names)) / len(p_names), 0.5 * (alpha_bounds[0] + alpha_bounds[1]))
            bnds = [(0.0, 1.0)] * len(p_names) + [alpha_bounds]
            res = minimize(hybrid_loss, v0, method='L-BFGS-B', bounds=bnds, options={'ftol': 1e-12, 'maxiter': 350})
            w = np.maximum(res.x[:-1], 0.0)
            w /= np.sum(w)
            a = np.clip(res.x[-1], alpha_bounds[0], alpha_bounds[1])

            oof_v4_nested[va_c] = a * (O_mat[va_c] @ w) + (1.0 - a) * expit(LO_mat[va_c] @ w)
            te_v4_nested[t_te_m] += (a * (T_mat[t_te_m] @ w) + (1.0 - a) * expit(LT_mat[t_te_m] @ w)) / N_FOLDS

            if f == N_FOLDS - 1:
                print(f"  Nested v4 Blend [{t_name:8s}] (alpha={a:.3f}): " +
                      ", ".join(f"{k}={val:.3f}" for k, val in zip(p_names, w) if val >= 0.015), flush=True)

    evaluate_predictions(train_pd, oof_v4_nested, folds, label="V4 STRICTLY-NESTED GRAND ENSEMBLE (20 S1 + 5 S2 + 2 S3)")

    oof_v2 = np.load(f"{OUT_DIR}/oof_champion.npy")
    oof_v3 = np.load(f"{OUT_DIR}/oof_v3_super.npy")

    print("\n=== STRICT HEAD-TO-HEAD FOLD PROGRESSION: v2 (0.99999212) -> v3 (0.99999514) -> v4 Nested ===", flush=True)
    for f in range(N_FOLDS):
        fm = folds == f
        r2, r3, r4 = roc_auc_score(y_tr[fm], oof_v2[fm]), roc_auc_score(y_tr[fm], oof_v3[fm]), roc_auc_score(y_tr[fm], oof_v4_nested[fm])
        p3, p4 = average_precision_score(y_tr[fm], oof_v3[fm]), average_precision_score(y_tr[fm], oof_v4_nested[fm])
        print(f"  Fold {f}: PR {p3:.8f} -> {p4:.8f} ({p4-p3:+.8f}) | ROC {r3:.10f} -> {r4:.10f} (err vs v3={(1-r4)/max(1-r3,1e-12):.3f}x, vs v2={(1-r4)/max(1-r2,1e-12):.3f}x)", flush=True)

    p2_a, r2_a = average_precision_score(y_tr, oof_v2), roc_auc_score(y_tr, oof_v2)
    p3_a, r3_a = average_precision_score(y_tr, oof_v3), roc_auc_score(y_tr, oof_v3)
    p4_a, r4_a = average_precision_score(y_tr, oof_v4_nested), roc_auc_score(y_tr, oof_v4_nested)
    print(f"  OVERALL: PR {p3_a:.8f} -> {p4_a:.8f} ({p4_a-p3_a:+.8f}) | ROC {r3_a:.10f} -> {r4_a:.10f} (err vs v3={(1-r4_a)/(1-r3_a):.3f}x, vs v2={(1-r4_a)/(1-r2_a):.3f}x)", flush=True)

    # Apply Upgraded v4 Right-Horizon Censoring Specialist (`test_tail_censored_v4.npy` + `test_tail_censored_lgb.npy`) on step > 695!
    tail_v4_path = f"{OUT_DIR}/test_tail_censored_v4.npy"
    tail_v2 = np.load(f"{OUT_DIR}/test_tail_censored_lgb.npy")
    if os.path.exists(tail_v4_path):
        tail_v4 = np.load(tail_v4_path)
        tail_ens = 0.75 * tail_v4 + 0.25 * tail_v2
    else:
        tail_ens = tail_v2

    rem_hours = (719.0 - test_pd['step'].values).astype(np.float64)
    w_cens = 0.50 * np.clip((24.0 - rem_hours) / 24.0, 0.0, 1.0)
    tc_te = test_pd['type'].isin(['TRANSFER', 'CASH_OUT']).values & (w_cens > 0)

    te_v4_horizon = te_v4_nested.copy()
    te_v4_horizon[tc_te] = (1.0 - w_cens[tc_te]) * te_v4_nested[tc_te] + w_cens[tc_te] * tail_ens[tc_te]

    np.save(f"{OUT_DIR}/oof_v4_nested.npy", oof_v4_nested)
    np.save(f"{OUT_DIR}/test_v4_horizon.npy", te_v4_horizon)
    np.save(f"{OUT_DIR}/test_v4_pure.npy", te_v4_nested)

    create_and_verify_submission(f"{OUT_DIR}/test_v4_horizon.npy", f"{ROOT_DIR}/submission_v4.csv")
    create_and_verify_submission(f"{OUT_DIR}/test_v4_horizon.npy", f"{ROOT_DIR}/submission.csv")
    create_and_verify_submission(f"{OUT_DIR}/test_v4_pure.npy", f"{SUB_DIR}/submission_v4_pure.csv")
    print(f"Completed v4 2-Round Graph Belief & Strictly-Nested Ensemble in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
