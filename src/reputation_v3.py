import numpy as np
import pandas as pd

REP_COLS = [
    'rep_dest_f_tr_cnt', 'rep_dest_f_ntr_rate',
    'rep_orig_f_tr_in_cnt', 'rep_orig_f_tr_in_rate',
    'rep_orig_f_co_cnt', 'rep_orig_f_nco_rate',
    'rep_orig_f_tr_out_cnt',
    'rep_newpair_dest_mule_risk', 'rep_newpair_orig_mule_risk',
    'up_rep_f_tr_out_cnt', 'up_rep_f_tr_in_cnt',
    'dn_rep_f_co_cnt', 'dn_rep_f_dest_cnt',
    'seam_prev_known_y', 'seam_next_known_y',
]


def _fit_rep_maps(origs, dests, type_ids, is_np, y_vals, scale_cnt: float):
    df = pd.DataFrame({'o': origs, 'd': dests, 't': type_ids, 'np': is_np, 'y': y_vals})
    ntr_in = df[(df['t'] == 1) & (df['np'] == 1)]
    gd = ntr_in.groupby('d')['y'].agg(['count', 'sum'])
    d_rate = (gd['sum'] + 3.0 * 0.03) / (gd['count'] + 3.0)
    d_cnt = gd['sum'] * scale_cnt

    nco_out = df[(df['t'] == 2) & (df['np'] == 1)]
    go = nco_out.groupby('o')['y'].agg(['count', 'sum'])
    o_co_rate = (go['sum'] + 3.0 * 0.03) / (go['count'] + 3.0)
    o_co_cnt = go['sum'] * scale_cnt

    o_tro_cnt = df[df['t'] == 1].groupby('o')['y'].sum() * scale_cnt
    return d_cnt, d_rate, o_co_cnt, o_co_rate, o_tro_cnt


def _apply_rep_maps(origs_q, dests_q, is_np_q, maps):
    d_cnt, d_rate, o_co_cnt, o_co_rate, o_tro_cnt = maps
    so = pd.Series(origs_q)
    sd = pd.Series(dests_q)
    c1 = sd.map(d_cnt).fillna(0.0).values.astype(np.float32)
    r1 = sd.map(d_rate).fillna(0.03).values.astype(np.float32)
    c2 = so.map(d_cnt).fillna(0.0).values.astype(np.float32)
    r2 = so.map(d_rate).fillna(0.03).values.astype(np.float32)
    c3 = so.map(o_co_cnt).fillna(0.0).values.astype(np.float32)
    r3 = so.map(o_co_rate).fillna(0.03).values.astype(np.float32)
    c4 = so.map(o_tro_cnt).fillna(0.0).values.astype(np.float32)
    return np.column_stack([
        c1, r1, c2, r2, c3, r3, c4,
        (is_np_q * r1).astype(np.float32),
        (is_np_q * r2).astype(np.float32),
    ])


def compute_nested_reputation_for_fold(
    origs_all: np.ndarray, dests_all: np.ndarray, type_ids_all: np.ndarray,
    is_np_all: np.ndarray, y_train: np.ndarray, folds_train: np.ndarray,
    links_df: pd.DataFrame, outer_val_fold: int | None
) -> np.ndarray:
    """
    Computes 100% NESTED LEAK-FREE confirmed-mule reputation + seam known labels
    across all N_all = N_train + N_test rows!
    - If `outer_val_fold` in {0..4}:
        * Outer validation fold `f` and `test` NEVER contribute any labels!
        * Inside `outer_train` (the 4 blocks != f), each block `b` uses ONLY the OTHER 3 blocks
          (scale_cnt = 5.0 / 3.0) so inner training has ZERO self/nested target leakage!
        * `outer_val` fold `f` and `test` use all 4 blocks of `outer_train` (scale_cnt = 5.0 / 4.0)!
    - If `outer_val_fold is None` (100% Full-Train retraining mode!):
        * Each of the 5 train blocks `b` uses the other 4 blocks (scale_cnt = 5.0 / 4.0)!
        * `test` uses all 5 train blocks (scale_cnt = 1.0)!
    """
    n_all = len(origs_all)
    n_tr = len(y_train)
    out = np.zeros((n_all, len(REP_COLS)), dtype=np.float32)

    o_tr = origs_all[:n_tr]
    d_tr = dests_all[:n_tr]
    t_tr = type_ids_all[:n_tr]
    np_tr = is_np_all[:n_tr]

    if outer_val_fold is not None:
        active_blocks = [b for b in range(5) if b != outer_val_fold]
        # Inner OOF for the 4 active training blocks (each uses 3 blocks -> scale 5/3)
        for b in active_blocks:
            ref_m = (folds_train != outer_val_fold) & (folds_train != b)
            maps_b = _fit_rep_maps(o_tr[ref_m], d_tr[ref_m], t_tr[ref_m], np_tr[ref_m], y_train[ref_m], scale_cnt=5.0 / 3.0)
            q_m = np.zeros(n_all, dtype=bool)
            q_m[:n_tr] = (folds_train == b)
            out[q_m, :9] = _apply_rep_maps(origs_all[q_m], dests_all[q_m], is_np_all[q_m], maps_b)

        # Outer val + test use all 4 active training blocks (scale 5/4)
        ref_outer = (folds_train != outer_val_fold)
        maps_val = _fit_rep_maps(o_tr[ref_outer], d_tr[ref_outer], t_tr[ref_outer], np_tr[ref_outer], y_train[ref_outer], scale_cnt=5.0 / 4.0)
        q_vt = np.zeros(n_all, dtype=bool)
        q_vt[:n_tr] = (folds_train == outer_val_fold)
        q_vt[n_tr:] = True
        out[q_vt, :9] = _apply_rep_maps(origs_all[q_vt], dests_all[q_vt], is_np_all[q_vt], maps_val)

        # Known labels vector for seam propagation: ONLY rows in `active_blocks` are known!
        known_y = np.full(n_all, -1, dtype=np.int8)
        known_mask_tr = (folds_train != outer_val_fold)
        known_y[:n_tr][known_mask_tr] = y_train[known_mask_tr].astype(np.int8)
        block_id = np.full(n_all, 99, dtype=np.int8)
        block_id[:n_tr] = folds_train.astype(np.int8)
    else:
        # Full-train mode: each of 5 blocks uses 4 blocks (scale 5/4); test uses all 5 (scale 1.0)
        for b in range(5):
            ref_m = (folds_train != b)
            maps_b = _fit_rep_maps(o_tr[ref_m], d_tr[ref_m], t_tr[ref_m], np_tr[ref_m], y_train[ref_m], scale_cnt=5.0 / 4.0)
            q_m = np.zeros(n_all, dtype=bool)
            q_m[:n_tr] = (folds_train == b)
            out[q_m, :9] = _apply_rep_maps(origs_all[q_m], dests_all[q_m], is_np_all[q_m], maps_b)

        maps_full = _fit_rep_maps(o_tr, d_tr, t_tr, np_tr, y_train, scale_cnt=1.0)
        q_te = np.zeros(n_all, dtype=bool)
        q_te[n_tr:] = True
        out[q_te, :9] = _apply_rep_maps(origs_all[q_te], dests_all[q_te], is_np_all[q_te], maps_full)

        known_y = np.full(n_all, -1, dtype=np.int8)
        known_y[:n_tr] = y_train.astype(np.int8)
        block_id = np.full(n_all, 99, dtype=np.int8)
        block_id[:n_tr] = folds_train.astype(np.int8)

    # Propagate node reputation across 1-hop links (`link_bwd`, `link_fwd`)
    link_bwd = links_df['link_bwd'].values
    link_fwd = links_df['link_fwd'].values
    has_up = link_bwd >= 0
    has_dn = link_fwd >= 0
    s_up = np.maximum(link_bwd, 0)
    s_dn = np.maximum(link_fwd, 0)

    # cols: 0=d_cnt, 2=o_tr_in_cnt, 4=o_co_cnt, 6=o_tro_cnt
    out[:, 9] = np.where(has_up, out[s_up, 6], -1.0)
    out[:, 10] = np.where(has_up, out[s_up, 2], -1.0)
    out[:, 11] = np.where(has_dn, out[s_dn, 4], -1.0)
    out[:, 12] = np.where(has_dn, out[s_dn, 0], -1.0)

    # Exact Seam Ground-Truth Label Propagation (allowed ONLY when linked tx has `known_y >= 0` AND is in a DIFFERENT block!)
    prev_tx = links_df['prev_tx'].values
    next_tx = links_df['next_tx'].values
    p_idx = np.maximum(prev_tx, 0)
    n_idx = np.maximum(next_tx, 0)

    allow_p = (prev_tx >= 0) & (known_y[p_idx] >= 0) & (block_id[p_idx] != block_id)
    allow_n = (next_tx >= 0) & (known_y[n_idx] >= 0) & (block_id[n_idx] != block_id)

    seam_p = np.full(n_all, -1.0, dtype=np.float32)
    seam_n = np.full(n_all, -1.0, dtype=np.float32)
    seam_p[allow_p] = known_y[p_idx[allow_p]].astype(np.float32)
    seam_n[allow_n] = known_y[n_idx[allow_n]].astype(np.float32)
    out[:, 13] = seam_p
    out[:, 14] = seam_n

    return out
