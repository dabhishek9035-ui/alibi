import numpy as np
import pandas as pd

REP_V4_COLS = [
    'rep_dest_f_tr_cnt', 'rep_dest_f_ntr_rate', 'rep_dest_f_eps',
    'rep_orig_f_tr_in_cnt', 'rep_orig_f_tr_in_rate', 'rep_orig_f_in_eps',
    'rep_orig_f_co_cnt', 'rep_orig_f_nco_rate',
    'rep_orig_f_tr_out_cnt', 'rep_orig_f_root_tr_cnt',
    'rep_dest_agent_f_co_cnt', 'rep_dest_agent_f_co_rate',
    'rep_newpair_dest_mule_risk', 'rep_newpair_orig_mule_risk',
    'up_rep_f_tr_out_cnt', 'up_rep_f_in_eps',
    'dn_rep_f_co_cnt', 'dn_rep_f_dest_eps',
    'seam_prev_known_y', 'seam_next_known_y', 'seam_hung_known_y',
]


def _distinct_ep_count_per_acct(accts: np.ndarray, steps: np.ndarray, ep_gap: int = 36) -> pd.Series:
    if len(accts) == 0:
        return pd.Series(dtype=np.float32)
    order = np.lexsort((steps, accts))
    a_s = accts[order]
    t_s = steps[order]
    new_ep = np.ones(len(a_s), dtype=np.int32)
    if len(a_s) > 1:
        same_ep = (a_s[1:] == a_s[:-1]) & ((t_s[1:] - t_s[:-1]) <= ep_gap)
        new_ep[1:][same_ep] = 0
    return pd.Series(new_ep).groupby(a_s).sum().astype(np.float32)


def _fit_rep_v4_maps(origs, dests, steps, type_ids, is_np, has_bwd_pt, y_vals, scale_cnt: float):
    df = pd.DataFrame({
        'o': origs, 'd': dests, 's': steps, 't': type_ids,
        'np': is_np, 'bwd': has_bwd_pt, 'y': y_vals
    })

    # 1) Destination incoming new-pair TRANSFER reputation + distinct fraud episodes!
    ntr_in = df[(df['t'] == 1) & (df['np'] == 1)]
    gd = ntr_in.groupby('d')['y'].agg(['count', 'sum'])
    d_rate = (gd['sum'] + 3.0 * 0.03) / (gd['count'] + 3.0)
    d_cnt = gd['sum'] * scale_cnt

    f_tr_in = df[(df['t'] == 1) & (df['y'] == 1)]
    d_eps = _distinct_ep_count_per_acct(f_tr_in['d'].values, f_tr_in['s'].values, ep_gap=36) * scale_cnt

    # 2) Origin new-pair CASH_OUT reputation
    nco_out = df[(df['t'] == 2) & (df['np'] == 1)]
    go = nco_out.groupby('o')['y'].agg(['count', 'sum'])
    o_co_rate = (go['sum'] + 3.0 * 0.03) / (go['count'] + 3.0)
    o_co_cnt = go['sum'] * scale_cnt

    # 3) Origin outgoing TRANSFER: total vs ROOT-SENDER ONLY (`bwd == 0`, fixes FP 596722!)
    o_tro_cnt = df[df['t'] == 1].groupby('o')['y'].sum() * scale_cnt
    o_root_tr_cnt = df[(df['t'] == 1) & (df['bwd'] == 0)].groupby('o')['y'].sum() * scale_cnt

    # 4) Destination Cash-Agent CASH_OUT fraud count & empirical-Bayes rate
    gd_co = nco_out.groupby('d')['y'].agg(['count', 'sum'])
    d_co_rate = (gd_co['sum'] + 10.0 * 0.01) / (gd_co['count'] + 10.0)
    d_co_cnt = gd_co['sum'] * scale_cnt

    return d_cnt, d_rate, d_eps, o_co_cnt, o_co_rate, o_tro_cnt, o_root_tr_cnt, d_co_cnt, d_co_rate


def _apply_rep_v4_maps(origs_q, dests_q, type_ids_q, is_np_q, maps):
    d_cnt, d_rate, d_eps, o_co_cnt, o_co_rate, o_tro_cnt, o_root_tr_cnt, d_co_cnt, d_co_rate = maps
    so = pd.Series(origs_q)
    sd = pd.Series(dests_q)

    c_d = sd.map(d_cnt).fillna(0.0).values.astype(np.float32)
    r_d = sd.map(d_rate).fillna(0.03).values.astype(np.float32)
    e_d = sd.map(d_eps).fillna(0.0).values.astype(np.float32)

    c_o_in = so.map(d_cnt).fillna(0.0).values.astype(np.float32)
    r_o_in = so.map(d_rate).fillna(0.03).values.astype(np.float32)
    e_o_in = so.map(d_eps).fillna(0.0).values.astype(np.float32)

    c_o_co = so.map(o_co_cnt).fillna(0.0).values.astype(np.float32)
    r_o_co = so.map(o_co_rate).fillna(0.03).values.astype(np.float32)

    c_o_tro = so.map(o_tro_cnt).fillna(0.0).values.astype(np.float32)
    c_o_root = so.map(o_root_tr_cnt).fillna(0.0).values.astype(np.float32)

    is_co_q = (type_ids_q == 2).astype(np.float32)
    c_d_co = (is_co_q * sd.map(d_co_cnt).fillna(0.0).values).astype(np.float32)
    r_d_co = np.where(type_ids_q == 2, sd.map(d_co_rate).fillna(0.01).values, 0.0).astype(np.float32)

    return np.column_stack([
        c_d, r_d, e_d,
        c_o_in, r_o_in, e_o_in,
        c_o_co, r_o_co,
        c_o_tro, c_o_root,
        c_d_co, r_d_co,
        (is_np_q * r_d).astype(np.float32),
        (is_np_q * r_o_in).astype(np.float32),
    ])


def compute_nested_reputation_v4(
    origs_all: np.ndarray, dests_all: np.ndarray, steps_all: np.ndarray,
    type_ids_all: np.ndarray, is_np_all: np.ndarray, links_df: pd.DataFrame,
    y_train: np.ndarray, folds_train: np.ndarray, outer_val_fold: int | None
) -> np.ndarray:
    """
    100% Nested Leak-Free v4 Reputation + Episode Clustering + Role Separation + Seam Propagation!
    """
    n_all = len(origs_all)
    n_tr = len(y_train)
    out = np.zeros((n_all, len(REP_V4_COLS)), dtype=np.float32)

    has_bwd_all = (links_df['hung_prev_tx'].values >= 0).astype(np.int8)
    o_tr = origs_all[:n_tr]
    d_tr = dests_all[:n_tr]
    s_tr = steps_all[:n_tr]
    t_tr = type_ids_all[:n_tr]
    np_tr = is_np_all[:n_tr]
    bwd_tr = has_bwd_all[:n_tr]

    if outer_val_fold is not None:
        active_blocks = [b for b in range(5) if b != outer_val_fold]
        for b in active_blocks:
            ref_m = (folds_train != outer_val_fold) & (folds_train != b)
            maps_b = _fit_rep_v4_maps(o_tr[ref_m], d_tr[ref_m], s_tr[ref_m], t_tr[ref_m], np_tr[ref_m], bwd_tr[ref_m], y_train[ref_m], scale_cnt=5.0 / 3.0)
            q_m = np.zeros(n_all, dtype=bool)
            q_m[:n_tr] = (folds_train == b)
            out[q_m, :14] = _apply_rep_v4_maps(origs_all[q_m], dests_all[q_m], type_ids_all[q_m], is_np_all[q_m], maps_b)

        ref_outer = (folds_train != outer_val_fold)
        maps_val = _fit_rep_v4_maps(o_tr[ref_outer], d_tr[ref_outer], s_tr[ref_outer], t_tr[ref_outer], np_tr[ref_outer], bwd_tr[ref_outer], y_train[ref_outer], scale_cnt=5.0 / 4.0)
        q_vt = np.zeros(n_all, dtype=bool)
        q_vt[:n_tr] = (folds_train == outer_val_fold)
        q_vt[n_tr:] = True
        out[q_vt, :14] = _apply_rep_v4_maps(origs_all[q_vt], dests_all[q_vt], type_ids_all[q_vt], is_np_all[q_vt], maps_val)

        known_y = np.full(n_all, -1, dtype=np.int8)
        known_mask_tr = (folds_train != outer_val_fold)
        known_y[:n_tr][known_mask_tr] = y_train[known_mask_tr].astype(np.int8)
        block_id = np.full(n_all, 99, dtype=np.int8)
        block_id[:n_tr] = folds_train.astype(np.int8)
    else:
        for b in range(5):
            ref_m = (folds_train != b)
            maps_b = _fit_rep_v4_maps(o_tr[ref_m], d_tr[ref_m], s_tr[ref_m], t_tr[ref_m], np_tr[ref_m], bwd_tr[ref_m], y_train[ref_m], scale_cnt=5.0 / 4.0)
            q_m = np.zeros(n_all, dtype=bool)
            q_m[:n_tr] = (folds_train == b)
            out[q_m, :14] = _apply_rep_v4_maps(origs_all[q_m], dests_all[q_m], type_ids_all[q_m], is_np_all[q_m], maps_b)

        maps_full = _fit_rep_v4_maps(o_tr, d_tr, s_tr, t_tr, np_tr, bwd_tr, y_train, scale_cnt=1.0)
        q_te = np.zeros(n_all, dtype=bool)
        q_te[n_tr:] = True
        out[q_te, :14] = _apply_rep_v4_maps(origs_all[q_te], dests_all[q_te], type_ids_all[q_te], is_np_all[q_te], maps_full)

        known_y = np.full(n_all, -1, dtype=np.int8)
        known_y[:n_tr] = y_train.astype(np.int8)
        block_id = np.full(n_all, 99, dtype=np.int8)
        block_id[:n_tr] = folds_train.astype(np.int8)

    # 1-hop upstream/downstream reputation propagation across `link_bwd` & `link_fwd`
    link_bwd = links_df['link_bwd'].values
    link_fwd = links_df['link_fwd'].values
    has_up = link_bwd >= 0
    has_dn = link_fwd >= 0
    s_up = np.maximum(link_bwd, 0)
    s_dn = np.maximum(link_fwd, 0)

    # 8=o_tro_cnt, 5=o_in_eps, 6=o_co_cnt, 2=d_eps
    out[:, 14] = np.where(has_up, out[s_up, 8], -1.0)
    out[:, 15] = np.where(has_up, out[s_up, 5], -1.0)
    out[:, 16] = np.where(has_dn, out[s_dn, 6], -1.0)
    out[:, 17] = np.where(has_dn, out[s_dn, 2], -1.0)

    # Cross-block seam known ground-truth label propagation (Greedy & Hungarian!)
    prev_tx = links_df['prev_tx'].values
    next_tx = links_df['next_tx'].values
    hp_tx = links_df['hung_prev_tx'].values
    hn_tx = links_df['hung_next_tx'].values

    p_idx = np.maximum(prev_tx, 0)
    n_idx = np.maximum(next_tx, 0)
    hp_idx = np.maximum(hp_tx, 0)
    hn_idx = np.maximum(hn_tx, 0)

    allow_p = (prev_tx >= 0) & (known_y[p_idx] >= 0) & (block_id[p_idx] != block_id)
    allow_n = (next_tx >= 0) & (known_y[n_idx] >= 0) & (block_id[n_idx] != block_id)
    allow_hp = (hp_tx >= 0) & (known_y[hp_idx] >= 0) & (block_id[hp_idx] != block_id)
    allow_hn = (hn_tx >= 0) & (known_y[hn_idx] >= 0) & (block_id[hn_idx] != block_id)

    seam_p = np.full(n_all, -1.0, dtype=np.float32)
    seam_n = np.full(n_all, -1.0, dtype=np.float32)
    seam_h = np.full(n_all, -1.0, dtype=np.float32)
    seam_p[allow_p] = known_y[p_idx[allow_p]].astype(np.float32)
    seam_n[allow_n] = known_y[n_idx[allow_n]].astype(np.float32)
    seam_h[allow_hp] = known_y[hp_idx[allow_hp]].astype(np.float32)
    seam_h[allow_hn] = np.maximum(seam_h[allow_hn], known_y[hn_idx[allow_hn]].astype(np.float32))

    out[:, 18] = seam_p
    out[:, 19] = seam_n
    out[:, 20] = seam_h

    return out
